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
//! by pharmacological dose-response curves, not receptor-level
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
//! psychiatry and biophysical modelling; we are not aware of another intelligence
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

use super::basal_forebrain;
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

// ─── Midafternoon dip of the circadian wake drive ──────────────
//
// Process C is not a single noon-peaking sine. Both the two-process
// model (Borbély 1982; Daan, Beersma & Borbély 1984) and the
// three-process model (Åkerstedt & Folkard, 1997) predict a secondary
// trough of alertness in the midafternoon — the "post-lunch dip" —
// and sleep-propensity curves show a secondary peak around 15:00,
// mirrored in the ~15:00 peak of sleep-related accidents (Monk 2005;
// the siesta window of cultures that observe it). A pure sine makes
// a wakeful 15:00 look exactly as alert as 11:00, so the model could
// never express afternoon sleepiness: the circadian wake drive sags
// only under the homeostatic term that is *supposed* to be partially
// rescued by Process C.
//
// The dip is a multiplicative factor — a Gaussian centred at
// phase 0.625 (15:00) with σ = 0.045 (~1.1 h). At the centre the
// wake drive falls to 65% of its sine value; at 13:30 and 16:30
// (1σ) it is ~88%; by late evening it has recovered completely. It
// multiplies, never adds: the drive cannot go negative, and the
// nocturnal floor stays at zero.

/// Depth of the midafternoon wake-drive dip (0 = none, 0.35 = sags
/// to 65% at the trough).
pub const CIRCADIAN_DIP_DEPTH: f32 = 0.35;
/// Phase of the dip centre — 0.625 = 15:00 with the 0.0 = midnight
/// convention.
pub const CIRCADIAN_DIP_PHASE: f32 = 0.625;
/// Width (σ, in phase units ≈ 2.4 h for a day) of the dip.
pub const CIRCADIAN_DIP_SIGMA: f32 = 0.045;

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
/// Measured plasma CRH clearance is biexponential: human CRH
/// disappears with t½ ≈ 30.5 min (J Endocrinol 1992, 133:487), and
/// ovine CRH in humans with fast/slow components of ~11.6 and ~73 min
/// (JCEM 1984, 58:192; components ~6 and ~55 min in JCEM 1982). The
/// modeled variable is the hypothalamic stress-drive signal — the
/// hypophyseal-portal CRH pulse rather than a peripheral plasma
/// measurement — so the fast component is used: 1.9e-3/s is a ~6 min
/// half-life, long enough for the signal to outlast a brief impulse
/// and short enough to clear once its cause is gone.
pub const CRH_METABOLIC_RATE: f32 = 1.9e-3;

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
/// exponentially — components at 4.1, 13.1, and 46.2 min — with a
/// mean terminal half-life of ~37 min (Reid et al. 1981; Foley et
/// al. 1979). The dominant functional pool turns over near the
/// mid-range component: ln(2)/1200 s ≈ 5.8e-4/s.
pub const ENDORPHIN_METABOLIC_RATE: f32 = 5.8e-4;

/// Vasopressin plasma clearance, per second.
///
/// AVP circulates unbound and is degraded by hepatic and renal
/// vasopressinases with a half-life of 10–35 min (modeled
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
/// reaches the model's [`MELATONIN_PEAK_LEVEL`] peak:
/// R = peak · k_clear.
pub const MELATONIN_PEAK_LEVEL: f32 = 0.80;
pub const MELATONIN_SECRETION_RATE: f32 = MELATONIN_PEAK_LEVEL * MELATONIN_METABOLIC_RATE;

/// Retinal illuminance for half-maximal acute melatonin suppression
/// (lux).
///
/// Light suppresses pineal AANAT within minutes via the
/// ipRGC → SCN → sympathetic outflow path — acute suppression of the
/// secretion drive itself, distinct from the slower phase-shift
/// (entrainment) channel the sleep-wake network already owns.
/// Ordinary room light suppresses substantially: Zeitzer et al.
/// (2000) showed the human response is far more sensitive than once
/// assumed, and later dose–response work puts the group ED50 for
/// ~1 h exposures near ~25 melanopic-EDI lux — well inside ordinary
/// room light (Brown et al., PLoS Biol 2022; Gooley et al., JCEM
/// 2011 measured ~90% suppression under ~200 lux room light).
/// EC50 = 30 photopic lux approximates the melanopic ED50 for
/// typical indoor spectra.
pub const MELATONIN_LIGHT_EC50_LUX: f32 = 30.0;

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
    if idx == crate::neurochemical::epinephrine::INDEX {
        Some(EPINEPHRINE_METABOLIC_RATE)
    } else if idx == crate::neurochemical::oxytocin::INDEX {
        Some(OXYTOCIN_METABOLIC_RATE)
    } else if idx == crate::neurochemical::endorphin::INDEX {
        Some(ENDORPHIN_METABOLIC_RATE)
    } else if idx == crate::neurochemical::vasopressin::INDEX {
        Some(VASOPRESSIN_METABOLIC_RATE)
    } else if idx == crate::neurochemical::cortisol::INDEX {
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

/// Serotonin attenuation of cortisol's valence drag.
///
/// In the defensive-system account of 5-HT (Deakin, 1991; Graeff et
/// al., 1996), elevated serotonergic tone — especially the
/// 5-HT1A arm — buffers the aversive response to stress: 5-HT1A
/// agonism attenuates HPA reactivity and the negative affect that
/// follows an aversive event, and tryptophan depletion *increases*
/// the cortisol response to psychosocial stress (Markus et al.,
/// Psychoneuroendocrinology 2000). The valence equation therefore
/// lets elevated serotonin soften the cortisol drag: the drag is
/// multiplied by `1 − BUFFER·srt_excess`, where `srt_excess` is
/// serotonin's excursion above its resting operating point. At or
/// below resting serotonin the drag is unchanged (baseline behavior
/// is untouched); only genuinely elevated 5-HT tone engages the
/// buffer, and the term is bounded so the drag is damped, never
/// abolished — matching the "stress-dampening, not stress-proofing"
/// profile of the real system.
pub const SEROTONIN_STRESS_BUFFER: f32 = 0.5;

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
    crate::state::sanitize::finite_or(
        // Floored at zero: cortisol below the resting level is not
        // "negative stress". The circadian nadir (~0.011) and any
        // post-restart trough sit under CORTISOL_RESTING_LEVEL, and
        // an unfloored fraction let that sub-rest reading cancel
        // genuine catecholamine elevation in the allostatic burden.
        ((cort - CORTISOL_RESTING_LEVEL) / (CORTISOL_PEAK_LEVEL - CORTISOL_RESTING_LEVEL)).max(0.0),
        0.0,
    )
}

/// Basal glucocorticoid floor for receptor-occupancy math. A living
/// system never sees literal zero — the substrate's 0 means a
/// quiescent HPA axis, physiologically equivalent to the circadian
/// trough (~CORTISOL_RESTING_LEVEL). Occupancy below the floor is
/// computed as resting, not adrenalectomy — the substrate has no
/// adrenalectomy state, and the envelope's left edge is the trough.
#[inline]
fn basal_cortisol(cort: f32) -> f32 {
    cort.max(CORTISOL_RESTING_LEVEL)
}

/// Mineralocorticoid-receptor occupancy at an absolute cortisol
/// level. MRs bind glucocorticoids with ~10× higher affinity than
/// GRs and are already >90% occupied at circadian baseline
/// (Reul & de Kloet, 1985), so Kd sits an order of magnitude below
/// the resting level of ~0.02.
#[inline]
pub(crate) fn mr_occupancy(cort: f32) -> f32 {
    let c = basal_cortisol(cort);
    c / (c + 0.002)
}

/// Glucocorticoid-receptor occupancy at an absolute cortisol level.
/// Measured occupancy is ~10% at the circadian trough and ~67–74%
/// at the stress/circadian peak (Reul & de Kloet, 1985) — too steep
/// a transition for single-site binding, so this uses a Hill
/// coefficient of 2 (GRs signal as dimers): c²/(c² + 0.06²) gives
/// ≈0.10 at rest and ≈0.64 at the 0.08 peak.
#[inline]
pub(crate) fn gr_occupancy(cort: f32) -> f32 {
    let c = basal_cortisol(cort);
    let c2 = c * c;
    c2 / (c2 + 0.0036)
}

/// Maximum of `mr × (1 − gr)` over the cortisol range — reached at
/// the circadian trough, ≈0.83. Used to normalize the facilitation
/// inverted-U to ≈1 at its optimum.
const LTP_FACILITATION_PEAK: f32 = 0.83;

/// Corticosteroid support of hippocampal LTP — an inverted-U against
/// absolute cortisol (Diamond et al., 1992: primed-burst potentiation
/// peaked at intermediate corticosterone and fell on both sides).
/// De Kloet et al. (1999) recast the curve as the MR/GR occupancy
/// ratio: plasticity is best when MRs are saturated and GRs only
/// partly occupied, and degrades as GR-dominated stress levels
/// recruit the low-affinity receptors. Resting cortisol sits at the
/// optimum; supra-peak levels suppress asymptotically — graded,
/// never a hard cutoff.
#[inline]
pub(crate) fn corticosteroid_ltp_facilitation(cort: f32) -> f32 {
    mr_occupancy(cort) * (1.0 - gr_occupancy(cort)) / LTP_FACILITATION_PEAK
}

/// Glucocorticoid enhancement of consolidation — the Roozendaal
/// inverted-U dose response (2000): post-training glucocorticoids at
/// moderate stress doses enhance consolidation, while low doses
/// contribute nothing and supra-peak doses lose the effect. Shaped
/// as x·e^{1−x} over the envelope fraction so it rises from ≈0 at
/// baseline, peaks ≈1 just under the physiological ceiling
/// (s ≈ 0.8–1.0), and decays toward 0 off the envelope.
#[inline]
pub(crate) fn glucocorticoid_consolidation_boost(cort_stress: f32) -> f32 {
    let x = cort_stress.max(0.0) / 0.8;
    x * (1.0 - x).exp()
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

/// Adenosine level (Process S) floor during sustained sleep.
///
/// The two-process model's lower asymptote (Daan, Beersma &
/// Borbély, 1984): exponential clearance is proportional to the
/// distance above this resting level, so the baseline never moves.
pub const ADENOSINE_LOWER_ASYMPTOTE: f32 = 0.20;

/// Adenosine level (Process S) ceiling during sustained wake.
///
/// The two-process model's upper asymptote — headroom is left below
/// 1.0 so the saturating exponential never pins the level.
pub const ADENOSINE_UPPER_ASYMPTOTE: f32 = 0.95;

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

/// Arousal level at or below which the waking descent has passed
/// drowsy onset into the N1 band — pre-sleep on the arousal axis
/// alone, no adenosine conjunct.
///
/// Arousal is the wake systems' own readout, so the deep-descent band
/// is definitional rather than diagnostic: whatever suppressed it —
/// orexin dropout, sensory quiet, a bare metabolic trough — a readout
/// this low IS drowsiness. Requiring adenosine to corroborate let the
/// phase claim Active while every downstream read (waves, emotion, the
/// channel board) could see the body nodding off. This is the same
/// boundary the mind's wave model applies (``N1_THETA_ALERTNESS``) —
/// the line where a generic waking read is pre-sleep, and it sits at
/// the floor of the measured wakeful envelope (~0.33) so only a real
/// descent crosses it.
pub const N1_AROUSAL_GATE: f32 = 0.35;

/// Arousal bound for staying drowsy once entered on the N1 path.
///
/// A small margin above the enter gate, in the same style as
/// [`DROWSY_AROUSAL_STAY`]: a genuine arousal recovery should release
/// the state, a borderline reading should not chatter it.
pub const N1_AROUSAL_STAY: f32 = 0.40;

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
/// negative feedback loop of the HPA axis — in vivo it sets on ~4 min
/// after the cortisol rise begins and is rate-sensitive (Posner et
/// al., Horm Res Paediatr 2024), abstracted here as an instantaneous
/// level drain.
///
/// The gain is dimensionless and applied against
/// [`ACTH_APPROACH_RATE`]: the drain is `cort_eff × gain × rate × dt`,
/// so the ACTH equilibrium is `acth* = target − gain·cort_eff`
/// regardless of how fast the pituitary approach runs. Writing the
/// drain as an absolute per-tick rate instead made it 12× stronger
/// than the approach once the approach was slowed to the measured
/// ~60 s onset scale, and a modest cortisol elevation crushed ACTH
/// to zero.
///
/// (Herman et al., 2016 — HPA axis negative feedback; de Kloet et al.,
/// 1998 — corticosteroid receptor-mediated feedback)
pub const HPA_CORTISOL_FEEDBACK_GAIN: f32 = 1.0;

/// CRH→ACTH transcription gain in the pituitary.
///
/// Portal CRH evokes ACTH release roughly in proportion to its
/// concentration at the corticotroph; the 0.8 gain sits inside the
/// measured CRH dose–response for ACTH secretion (Gibson et al.,
/// Endocrinology 1986) once the [0, 1] level scale is mapped onto
/// portal CRH occupancy.
pub const CRH_TO_ACTH_GAIN: f32 = 0.8;

/// ACTH first-order approach rate toward its CRH-driven target, per
/// second.
///
/// Plasma ACTH becomes measurable ~1–5 min after a stressor and the
/// cortisol response lags further behind it (detectable ~10 min,
/// peaking ~20–30 min; Dickerson & Kemeny, 2004). A time constant of
/// ~60 s (rate 0.017/s) puts the pituitary response on the measured
/// onset scale rather than the previous τ ≈ 5 s, which collapsed the
/// ACTH lag to a few integration steps. The ACTH→cortisol and
/// cortisol-feedback arms provide the rest of the axis's delay.
pub const ACTH_APPROACH_RATE: f32 = 0.017;

/// Phasic-burst decay time constant (seconds).
///
/// FSCV-measured phasic dopamine transients peak in <0.5 s and decay
/// with τ ≈ 1.4–1.7 s in vivo (VTA τ 1.4 s; LC noradrenaline τ 1.7 s —
/// Courtney & Ford, J Neurosci 2014, 34:7645). τ = 1.5 s keeps the
/// burst on the measured extrasynaptic timescale — the previous
/// 0.80/step retention gave τ ≈ 0.45 s, clearing transients ~3×
/// faster than the transporter-bound decay.
pub const PHASIC_DECAY_TAU_SECS: f32 = 1.5;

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
///    Each factor's turnover is proportional to its adaptation rate,
///    ordered by the biological cascade (5.0×, 1.0×, 0.2× for
///    desensitization, internalization, sensitivity respectively —
///    dephosphorylation is fast, membrane recycling intermediate,
///    receptor synthesis slow). This ensures that:
///    - In normal overstimulation: desensitization carries the acute
///      adaptation on the measured minutes timescale, and recovers
///      quickly once the drive drops.
///    - In extreme burnout: health-scaled downregulation weakens as
///      effective deviation collapses, letting turnover restore
///      function; under sustained strong drive the factors correctly
///      stay downregulated (chronic agonist → chronic tolerance).
///
/// These mechanisms are always active — no thresholds, no recovery
/// zones, no limit cycles. The system smoothly transitions between
/// normal adaptation and recovery as receptor health and deviation
/// change.
pub const RECEPTOR_TURNOVER_RATE: f32 = 0.0001;

// ─────────────────────────────────────────────────────────────────
//  Chemical identity
// ─────────────────────────────────────────────────────────────────
//
// There is no chemical enum. Each chemical's identity is its own
// module — `crate::neurochemical::dopamine`, `…::serotonin`, … —
// and its `INDEX` const. The `id` field on `Neurochemical` stores
// that index as u8; `crate::neurochemical::spec::SPECS` is the
// registry that assembles every module's physical spec.
//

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
///   8     level                  f32       current concentration [0.0, 1.0]
///  12     baseline               f32       homeostatic set-point (adapts slowly)
///  16     receptor_sensitivity   f32       how strongly effects are felt [0.5, 2.0]
///  20     velocity               f32       rate of change (momentum)
///  24     receptor_subtypes      [f32; 2]  subtype balance (D1/D2, 5-HT1A/5-HT2A)
///  32     desensitization_factor f32       fast phosphorylation-based adaptation
///  36     internalization_factor f32       slow membrane-removal adaptation
///  40     tonic_level            f32       background sustained level (slow-changing)
///  44     phasic_level           f32       burst-firing transient (fast-decaying)
///  48     vesicular_pool         f32       vesicle pool fullness [0.0, 1.0]
///  52     id                     u8        chemical INDEX discriminant
///  53     _pad                   [u8; 3]   alignment to 56
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Neurochemical {
    /// Milliseconds-timestamp of the last significant level shift.
    pub last_shift_at: u64,
    /// Current concentration, in `[0.0, 1.0]`.
    pub level: f32,
    /// Homeostatic set-point (adapts slowly).
    pub baseline: f32,
    /// Receptor sensitivity — how strongly effects are felt, in `[0.5, 2.0]`.
    pub receptor_sensitivity: f32,
    /// Rate of change (momentum) of the level.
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
    /// Tonic (background, sustained) level. Changes slowly, representing
    /// baseline firing rate. For dopamine, tonic level activates
    /// high-affinity D2 receptors (mood maintenance). For serotonin,
    /// tonic level activates high-affinity 5-HT1A receptors (anxiolytic).
    /// Finite but not range-limited. Initialized to the default baseline.
    pub tonic_level: f32,
    /// Phasic (burst-firing, transient) level. Decays quickly (seconds),
    /// representing burst firing events. For dopamine, phasic bursts
    /// activate low-affinity D1 receptors (reward signaling). For
    /// serotonin, phasic bursts activate low-affinity 5-HT2A receptors
    /// (excitatory). Finite but not range-limited. Initialized to 0.0.
    pub phasic_level: f32,
    /// Vesicular pool fullness in `[0.0, 1.0]`. Represents the readily
    /// releasable vesicle pool. On impulse (rapid level increase), the
    /// pool is depleted. When the pool is low, impulses have reduced
    /// effect (short-term synaptic depression). Synthesis and reuptake
    /// slowly replenish it. The bound is enforced at impulse and tick
    /// — a negative pool would invert the sign of the next delivered
    /// dose.
    pub vesicular_pool: f32,
    /// `INDEX` discriminant identifying which chemical this is.
    pub id: u8,
    /// Alignment padding to reach 56 bytes.
    pub _pad: [u8; 3],
}

impl Neurochemical {
    /// Create a neurochemical at its spec baseline, zero velocity,
    /// normal receptor sensitivity. `id` is the chemical's module
    /// `INDEX` (see `crate::neurochemical::<name>::INDEX`).
    pub fn new(id: usize, now_ms: u64) -> Self {
        let sp = crate::neurochemical::spec::spec(id);
        Self {
            last_shift_at: now_ms,
            level: sp.baseline,
            baseline: sp.baseline,
            receptor_sensitivity: sp.sensitivity,
            velocity: 0.0,
            receptor_subtypes: sp.receptor_subtypes,
            desensitization_factor: 1.0,
            internalization_factor: 1.0,
            tonic_level: sp.baseline,
            phasic_level: 0.0,
            vesicular_pool: 1.0,
            id: id as u8,
            _pad: [0; 3],
        }
    }

    /// The **effective level** — what consumers of neurochemical state
    /// actually see. This is `level × receptor_sensitivity ×
    /// desensitization_factor × internalization_factor`. The result is
    /// finite but not range-limited.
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
        let raw = self.level
            * self.receptor_sensitivity
            * self.desensitization_factor
            * self.internalization_factor;
        crate::state::sanitize::finite_or(raw, 0.0)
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
        let id = self.id as usize;
        match id {
            crate::neurochemical::dopamine::INDEX => {
                // D1 (excitatory) increases effective signaling,
                // D2 (inhibitory) decreases it. The net effect is
                // weighted by subtype balance.
                //
                // The formula `base * (d1 - d2) / total * 2.0 + base`
                // carries the full subtype-weighted signal; only
                // non-finite results fall back to the finite base.
                let d1 = self.receptor_subtypes[0];
                let d2 = self.receptor_subtypes[1];
                let total = d1 + d2;
                if total > 0.0 {
                    let raw = base * (d1 - d2) / total * 2.0 + base;
                    crate::state::sanitize::finite_or(raw, base)
                } else {
                    base
                }
            }
            crate::neurochemical::serotonin::INDEX => {
                // 5-HT1A (anxiolytic) promotes calm signaling,
                // 5-HT2A (hallucinogenic) promotes excitatory signaling.
                // The net effect is neutral at a 50/50 balance, biased
                // up or down by the relative receptor weights.
                let ht1a = self.receptor_subtypes[0];
                let ht2a = self.receptor_subtypes[1];
                let total = ht1a + ht2a;
                if total > 0.0 {
                    let balance = (ht1a - ht2a) / total;
                    crate::state::sanitize::finite_or(base * (1.0 + 0.3 * balance), base)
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
        // The pool is a [0, 1] fullness fraction — the same bound the
        // tick enforces. Clamping here matters: an unclamped depletion
        // can drive the pool negative (magnitude > ~3.3 empties it past
        // zero), after which `pool_factor` goes negative and a positive
        // impulse *delivers a negative dose* — the sign flips and the
        // chemical moves the wrong way until the next tick repairs it.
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
            // Non-finite pool state cannot propagate into the delivered
            // impulse; a negative pool (only reachable through the
            // unclamped path this clamp now closes) reads as empty.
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

        // Velocity is a dynamics state variable, not a signal — it
        // gets a stability bound, not a range clamp on the signal.
        // Without this, a large impulse (even after IPC-level
        // magnitude checks) sets velocity to an enormous value that
        // decays geometrically and keeps the chemical saturated for
        // hundreds of ticks — a local DoS that distorts the whole
        // neurochemical state. [-1, 1] is generous: normal impulses
        // produce velocities orders of magnitude smaller.
        self.velocity = crate::state::sanitize::finite_clamp(
            crate::state::sanitize::finite_or(self.velocity + effective_magnitude * 0.3, 0.0),
            -1.0,
            1.0,
        );
        // Level is deliberately NOT range-clamped here: the impulse is
        // a dose, and the integrator state may overshoot [0, 1]
        // transiently — the homeostatic force then responds to the
        // true perturbation size, and the tick clamps the observable
        // bound each step (tests/ipc.rs pins this contract: finite
        // impulses must not be limited to ±1). Only non-finite values
        // are neutralized.
        self.level = crate::state::sanitize::finite_or(self.level + effective_magnitude, 0.0);

        // Phasic burst: positive impulses trigger a transient burst
        // that activates low-affinity receptors (D1 for DA, 5-HT2A for SRT)
        if effective_magnitude > 0.0 {
            let next_phasic = self.phasic_level + effective_magnitude * 0.5;
            // Finite but not range-limited — burst firing legitimately
            // exceeds the tonic ceiling (tests/nan_defense.rs pins this
            // for both dopamine and serotonin); the tick owns the bound.
            self.phasic_level = crate::state::sanitize::finite_or(next_phasic, 0.0);
        } else if effective_magnitude < 0.0
            && self.id as usize == crate::neurochemical::dopamine::INDEX
        {
            // Negative RPE → phasic pause. A negative reward prediction
            // error is encoded by dopaminergic neurons as a brief pause
            // in burst firing — a transient dip of phasic dopamine below
            // baseline, not a tonic depletion (Schultz et al., Science
            // 1997; Bayer & Glimcher, Neuron 2005). The Python mind
            // sends exactly this signal — prefrontal.py preserves the
            // sign of the RPE ("a negative RPE is a dopamine dip") —
            // but a negative impulse used to be a pure tonic drain: the
            // fast phasic channel that brain_waves' gamma gain and the
            // D1/D2 readout watch never saw the event. A negative
            // impulse now registers a *signed* phasic dip: phasic_level
            // goes negative, decays with the same ~1.5 s time constant
            // as the burst, and transiently lowers the effective level
            // below baseline (base + phasic·D1·0.3) before recovering.
            // Only dopamine carries the signed dip — the pause code is
            // dopaminergic, and every other chemical's phasic level is
            // clamped to [0, 1] each tick anyway. The tonic drain is
            // kept: the affective consequence of a bad outcome is real
            // and should persist on the seconds-to-minutes scale.
            let next_phasic = self.phasic_level + effective_magnitude * 0.5;
            self.phasic_level = crate::state::sanitize::finite_or(next_phasic, 0.0);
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
/// - Orexin excites histamine, NE, DA, and ACh (wake promotion);
///   the catecholamine return legs are alpha-2 inhibition, so the
///   arousal loop is negative feedback, not mutual excitation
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
/// ## Weight tiers (literature-derived, 2025 reweighting)
///
/// Every nonzero entry was re-derived against primary literature
/// (slice electrophysiology, microdialysis, receptor pharmacology).
/// Weights use a graded tier scale rather than the original uniform
/// ±0.10:
/// - **±0.05** — weak/modulatory: real but indirect, region-dependent,
///   or dose-ambiguous mechanisms.
/// - **±0.10** — moderate: documented direct receptor mechanism,
///   the diffuse volume-transmission baseline.
/// - **±0.15** — strong: canonical drive or brake (e.g. orexin→histamine
///   OX2R on TMN, glutamate→oxytocin burst drive).
/// - **±0.20** — dominant: the defining input of a nucleus
///   (glutamate→GABA E/I axis at -0.30; CRH→endorphin secretagogue;
///   orexin→histamine arousal).
/// - **±0.30** — axis-defining trigger (ACh→EPI: preganglionic
///   cholinergic stimulation of the adrenal medulla).
///
/// Sign corrections vs the original matrix (each literature-backed):
/// HIST→DA (+→−, H3 heteroreceptors inhibit striatal DA release),
/// DA→NE (+→−, D2 autoreceptors on LC), DA→ACh (+→−, D2R inhibits
/// striatal cholinergic interneurons), ACh→GABA (−→+, nAChRs drive
/// GABA release), END→GABA (+→−, MOR presynaptically inhibits GABA
/// release — the classic disinhibition mechanism), DA→GLU (+→−, D2R
/// inhibits corticostriatal glutamate release), SRT→GLU (−→+, 5-HT2A
/// raises PFC EPSCs), NE→OXY (−→+, α1 excites OT burst neurons),
/// END→OXY (+→−, opioids tonically suppress OT release), DA→END
/// (+→−, D2 inhibits melanotroph β-END), GABA→END (+→−), GLU→END
/// (−→+), NE→END (−→+), CORT→VP (+→−, glucocorticoid negative feedback
/// on parvocellular AVP), GABA→ECB (+→−, GABA hyperpolarizes the
/// postsynaptic cell that synthesizes eCBs).
///
/// Key principles:
/// - **Monoamines interact weakly-to-moderately** (0.05–0.15) through
///   volume transmission — they diffuse broadly and have modulatory,
///   not strong, effects on each other. The diffuse tier was originally
///   calibrated at 0.05, which sat under the measurable-propagation
///   floor: in the causal assay (eval/assay.py) a suprathreshold impulse
///   moved its strongest coupled responder by ~0.01-0.02 on average
///   (0.61 responders ≥0.02), so the recurrent web was present in
///   structure but below threshold in effect. The moderate tier is 0.10
///   — effective coupling 0.015 at COUPLING_SCALE=0.15 — so diffuse
///   modulatory influence actually propagates while staying well below
///   the homeostatic rate of 0.04.
/// - **GLU↔GABA is the strong E/I axis** (-0.30 GABA→GLU, +0.15
///   GLU→GABA). This asymmetric negative feedback loop stabilizes
///   excitation-inhibition balance: GLU rises → drives GABA up
///   (feedback inhibition) → GABA suppresses GLU. Adenosine A1
///   (-0.15) and endocannabinoid CB1 DSE (-0.15) are the other two
///   major presynaptic glutamate brakes.
/// - **Cortisol has almost no positive couplings.** Production is owned
///   by the HPA cascade (maturation-gated, SHRP). The matrix carries
///   only documented suppressive feedback (GABA, OXY, END, ECB, MEL,
///   ADN) plus two weak documented exceptions kept small: BDNF→CORT
///   (+0.05, central BDNF activates HPA — Givalois et al., Endocrinology
///   2004) and OX→CORT (+0.10, orexin-A directly stimulates
///   adrenocortical cortisol via OX1-R — Spinazzi et al., JCEM 2001).
///   SRT/NE/EPI→CORT stay 0: their HPA effects act upstream through
///   CRH→ACTH and are already represented in the CRH row.
/// - **Peptides (OXY, END, VP) interact weakly-to-strongly by
///   mechanism** — GLU→OXY (+0.20) is the milk-ejection burst drive;
///   VP→END (+0.10) potentiates the CRH effect on β-END. CRH→END stays
///   0: the CRH→β-END secretagogue pathway is owned by the
///   maturation-gated POMC/ACTH co-release drive.
/// - **BDNF is supported by monoamines and activity** (GLU +0.15
///   canonical, SRT/NE/DA/ACh +0.10) **and suppressed by cortisol**
///   (-0.20, the strongest negative trophic coupling).
/// - **All positive feedback loops are bounded by strong inhibitory
///   brakes** — e.g. the CRH↔NE and OX↔CRH mutual excitation loops are
///   each opposed by GABA (-0.15/-0.20), END, ECB, and MEL inputs.
///   With COUPLING_SCALE=0.15, effective coupling is ≤0.045,
///   below the homeostatic rate of 0.04 per unit deviation, and the
///   autoreceptor nonlinearity bounds suprathreshold deviations.
pub const DEFAULT_COUPLING_MATRIX: CouplingMatrix = [
    // DA  →  how others affect dopamine
    // END→DA (+0.15): mu-opioid receptors on VTA GABA interneurons →
    //   disinhibition of DA neurons (Johnson & North, 1992; Di Chiara &
    //   Imperato, 1988). Raised from +0.10 — the canonical DA driver.
    // GABA→DA (-0.20): VTA GABA interneurons + striatal GABA-A — the
    //   dominant inhibitory input (Johnson & North, 1992).
    // GLU→DA (+0.15): NMDA/AMPA drive of VTA DA burst firing
    //   (Chergui, 1993; Overton & Clark, 1997).
    // ACh→DA (+0.15): presynaptic nAChRs (α6β2) on DA terminals gate
    //   release (Grady et al., 2002; Exley & Cragg, 2008).
    // OX→DA (+0.15): OX1R/OX2R directly excite VTA DA neurons;
    //   intra-VTA orexin raises NAc DA (Korotkova, J Neurosci 2003).
    // SRT→DA (-0.15): 5-HT2C tonic inhibition of accumbal/striatal DA
    //   release (De Deurwaerdère et al., J Neurosci 2004). Matrix value
    //   is inert — the region-specific override always applies.
    // HIST→DA (-0.10): SIGN FLIPPED — H3 heteroreceptors presynaptically
    //   inhibit striatal DA release (Schlicker et al., J Neural Transm
    //   1993); the old +0.10 had the sign backwards.
    // ADN→DA (-0.15): A1R plus the striatal A2A–D2 heteromer — A2A
    //   activation lowers D2 affinity/efficacy (Ferré et al., PNAS 2015);
    //   A1R suppresses evoked DA release (Quarta, 2004).
    // CORT→DA (+0.10): glucocorticoids potentiate dopaminergic
    //   signaling — intra-PFC corticosterone increases DA efflux
    //   (Butts et al., 2011); slows NAc DA clearance via uptake2/OCT3
    //   (Graf et al., 2013); systemic CORT elevates NAc DA
    //   (Piazza et al., PNAS 1996).
    // OXY→DA (+0.10): OTR on VTA DA/glutamate neurons raises excitatory
    //   drive (Hung et al., Science 2017; Xiao et al., Neuron 2017).
    // BDNF→DA (+0.10): TrkB in VTA enhances DA neuron function/release
    //   (Goggi et al., 2003).
    // ECB→DA (+0.10): CB1 on VTA GABA terminals → disinhibition;
    //   cannabinoids raise NAc DA (Cheer et al., 2007).
    // NE→DA (+0.10): α1-adrenoceptor excitation of VTA DA neurons
    //   (Grenhoff & Svensson, 1993).
    // VP→DA (+0.05): V1 receptors on VTA neurons modulate DA activity —
    //   weak (Xiao et al., Neuron 2017).
    // CRH→DA (+0.05): CRH-R1 in VTA potentiates DA release under stress —
    //   weak, dose-dependent (Wanat et al., Neuron 2008).
    // EPI→DA (+0.05): adrenal EPI acts via arousal/β-adrenergic feedback
    //   — indirect only.
    // MEL→DA (-0.10): melatonin inhibits DA release (Zisapel, 2001).
    [
        0.00, -0.15, 0.10, 0.15, -0.20, 0.15, 0.10, 0.10, 0.15, -0.10, -0.15, 0.10, 0.10, 0.05,
        0.05, 0.15, 0.05, -0.10,
    ],
    // SRT →  how others affect serotonin
    // GLU→SRT (+0.15): ionotropic glutamate excites DRN 5-HT neurons
    //   (Levine & Jacobs, 1992).
    // NE→SRT (+0.15): α1-adrenoceptors provide obligatory tonic
    //   excitatory drive to DRN 5-HT neurons (Brown et al., J Neurosci
    //   2002; Baraban & Aghajanian, 1980).
    // OX→SRT (+0.15): direct OX2R/OX1R excitation of DRN 5-HT neurons
    //   (Brown, J Neurosci 2002; Liu, J Neurosci 2002).
    // GABA→SRT (-0.15): DRN GABA interneurons + GABA-A on 5-HT neurons —
    //   major inhibitory input (Tao & Auerbach, 2000).
    // DA→SRT (-0.10): D2 receptors on DRN neurons inhibit serotonergic
    //   firing (Aman et al., 2007).
    // CORT→SRT (-0.10): GR activation reduces 5-HT release/turnover
    //   acutely (Chaouloff, 1993).
    // CRH→SRT (-0.10): CRF (esp. CRF1) inhibits DRN 5-HT firing/release
    //   at low dose (Kirby et al., 2000; Price et al., 2002).
    // OXY→SRT (+0.10): OTR on DRN neurons; OXT–5-HT coupling in social
    //   reward (Dölen et al., Nature 2013).
    // END→SRT (+0.10): MOR disinhibits DRN via GABA interneurons;
    //   morphine raises 5-HT release (Tao & Auerbach, 1995).
    // HIST→SRT (+0.10): H1-mediated direct excitation of DRN 5-HT
    //   neurons (Brown et al., J Neurosci 2002).
    // BDNF→SRT (+0.10): TrkB trophic support of 5-HT neurons; raises
    //   5-HT turnover (Siuciak et al., 1996).
    // ACh→SRT (+0.05): nAChR activation increases 5-HT release; muscarinic
    //   effects mixed — weak net positive (Li et al., 1998).
    // ECB→SRT (+0.05): low-dose cannabinoids raise DRN firing via
    //   glutamatergic disinhibition; CB1 can inhibit release — net weak
    //   positive (Bambico et al., J Neurosci 2007).
    // ADN→SRT (-0.05): A1-mediated inhibition of 5-HT release — weak
    //   (Adell & Artigas).
    // MEL→SRT (-0.05): MT1/MT2 in raphe weakly reduce 5-HT turnover —
    //   weak/indirect.
    // VP→SRT (0.00), EPI→SRT (0.00): no documented direct mechanism.
    [
        -0.10, 0.00, 0.15, 0.05, -0.15, 0.15, -0.10, 0.10, 0.10, 0.10, -0.05, 0.10, 0.05, 0.00,
        -0.10, 0.15, 0.00, -0.05,
    ],
    // NE  →  how others affect norepinephrine
    // GABA→NE (-0.20): dense GABAergic inhibition of LC (PGi) — the
    //   dominant inhibitory input (Aston-Jones et al., 2004).
    // END→NE (-0.20): MOR densely expressed on LC noradrenergic
    //   dendrites; β-endorphin directly inhibits NE release — canonical
    //   (Van Bockstaele, J Neurosci 1996; Bird & Kuhar, 1977).
    // GLU→NE (+0.15): PGi glutamate is the major fast excitatory drive
    //   to LC (Ennis & Aston-Jones, 1988).
    // OX→NE (+0.15): OX1R directly excites LC — densest orexin projection
    //   target (Hagan et al., 1999; Horvath, 1999).
    // CRH→NE (+0.15): CRH is the dominant excitatory peptidergic input
    //   to LC via CRH1 — direct depolarization (Valentino, Brain Res
    //   1983; Curtis et al., JPET 1997). Raised from +0.10.
    // DA→NE (-0.10): SIGN FLIPPED — D2 autoreceptors on LC inhibit
    //   firing/release (Aghajanian & Bunney, 1977); the old +0.10 had
    //   the sign backwards.
    // SRT→NE (-0.10): 5-HT inhibits LC via 5-HT1A — net inhibitory tone
    //   (Aston-Jones et al., 1991).
    // MEL→NE (-0.10): melatonin reduces LC firing/NE release.
    // ACh→NE (+0.10): nAChR excites LC neurons (Engberg & Svensson, 1980).
    // HIST→NE (+0.10): histamine excites LC via H1 postsynaptic (arousal);
    //   H3 presynaptic inhibition counteracts — net modest excitation
    //   (Korotkova, 2005).
    // BDNF→NE (+0.10): TrkB trophic maintenance of LC neurons.
    // ADN→NE (-0.10): A1 presynaptic inhibition of NE release — classic
    //   heteroreceptor (was 0).
    // ECB→NE (-0.10): CB1 presynaptic inhibition of NE release
    //   (Schlicker & Kathmann, 2001) (was 0).
    // CORT→NE (+0.05): GR induces TH/PNMT, sustaining LC output during
    //   stress (Makino et al., 2002) — weak.
    // VP→NE (+0.05): AVP excites LC / synergizes with CRH in the stress
    //   axis — weak.
    // EPI→NE (+0.05): adrenal EPI feeds arousal indirectly via vagal/
    //   NTS→LC — weak (downgraded from +0.10).
    // OXY→NE (-0.05): OXT attenuates LC/HPA stress responses — weak,
    //   mostly indirect (Neumann, 2002).
    [
        -0.10, -0.10, 0.00, 0.10, -0.20, 0.15, 0.05, -0.05, -0.20, 0.10, -0.10, 0.10, -0.10, 0.05,
        0.15, 0.15, 0.05, -0.10,
    ],
    // ACh →  how others affect acetylcholine
    // GLU→ACh (+0.15): intra-BF kainate/AMPA drives cortical ACh release;
    //   glutamatergic tone required for evoked release (Fadel/Moore).
    // OX→ACh (+0.15): OX1R/OX2R directly excite BF cholinergic neurons;
    //   intra-BF OxA raises PFC ACh release (Eggermann et al.,
    //   Neuroscience 2001). Raised from +0.10.
    // NE→ACh (+0.10): α1-adrenoceptor excites BF cholinergic neurons
    //   (Fort et al., 1995; Tzavara et al., Mol Psychiatry 2006).
    // HIST→ACh (+0.10): H1R excites BF cholinergic neurons; TMN
    //   stimulation raises cortical ACh (Haas & Panula, Physiol Rev
    //   2003).
    // BDNF→ACh (+0.10): BDNF supports BF cholinergic neuron
    //   survival/function; acute facilitatory modulation.
    // GABA→ACh (-0.10): GABAergic inhibition of BF cholinergic neurons;
    //   GABA-A on cholinergic terminals (Beani et al., JPET 1986).
    // MEL→ACh (-0.10): melatonin inhibits ACh release — sleep promotion.
    // DA→ACh (-0.05): SIGN FLIPPED — D2R inhibits striatal cholinergic
    //   interneuron pacemaking/ACh release; D1/mPFC facilitation
    //   partially offsets — net weak negative (DeBoer & Abercrombie,
    //   1996; Maurice et al., J Neurosci 2004).
    // SRT→ACh (-0.05): presynaptic 5-HT1B/5-HT3 inhibit striatal/cortical
    //   ACh release; 5-HT2A facilitates — net weak negative (Gillet et
    //   al., 1985; Jackson et al., 1988).
    // END→ACh (-0.05): opioids reduce cortical ACh release — sedation
    //   (MOR presynaptic inhibition) (was 0).
    // ECB→ACh (-0.10): CB1 presynaptic inhibition of ACh release
    //   (Kano et al., Physiol Rev 2009) (was 0).
    // ADN→ACh (-0.15): A1R inhibits evoked cortical/striatal ACh release
    //   in vivo — mimicked by CPA, blocked by DPCPX (Materi, Rasmusson &
    //   Semba, Neuroscience 2000) (was 0 — the biggest ACh omission).
    // CORT→ACh (0.00), OXY→ACh (0.00), VP→ACh (0.00), CRH→ACh (0.00),
    //   EPI→ACh (0.00): no documented direct mechanism.
    [
        -0.05, -0.05, 0.10, 0.00, -0.10, 0.15, 0.00, 0.00, -0.05, 0.10, -0.15, 0.10, -0.10, 0.00,
        0.00, 0.15, 0.00, -0.10,
    ],
    // GABA → how others affect GABA
    // GLU→GABA (+0.15): ionotropic excitation drives interneuron
    //   firing/release — activity-dependent feedback inhibition, the
    //   core E/I gain-control mechanism (raised from +0.10).
    // OXY→GABA (+0.15): OTR excites GABAergic interneurons → large rise
    //   in sIPSCs (hippocampus, amygdala; Mühlethaler/Zaninetti, EJN
    //   2000) (raised from +0.10).
    // MEL→GABA (+0.10): melatonin potentiates GABAergic transmission.
    // SRT→GABA (+0.10): 5-HT excites cortical interneurons (5-HT2A/5-HT3)
    //   raising GABA release; inhibits VLPO sleep GABA neurons —
    //   region-dependent, net weak positive.
    // BDNF→GABA (+0.10): BDNF supports interneuron maturation/GABA
    //   release (Henneberger/Rutherford).
    // VP→GABA (+0.05): AVP modulates/increases GABA release (SON,
    //   amygdala) — weak (was 0).
    // CRH→GABA (+0.10): CRF increases mIPSC frequency/GABA release via
    //   CRFR1 in CeA (Roberto et al., Biol Psychiatry 2010) (was 0).
    // DA→GABA (-0.10): D2 presynaptic inhibition of GABA release
    //   (striatum); D1 facilitation in some circuits — net negative
    //   (Pisani et al., J Neurosci 2000).
    // NE→GABA (-0.10): presynaptic α2 inhibits GABA release; NA inhibits
    //   VLPO/BF sleep-promoting GABA neurons (Matsuo et al., J
    //   Neurophysiol 2003).
    // EPI→GABA (-0.10): adrenergic presynaptic suppression, paralleling
    //   NE.
    // HIST→GABA (-0.10): H3 heteroreceptors inhibit GABA release (H1
    //   excitation of some GABA neurons counteracts — Haas & Panula,
    //   2003).
    // CORT→GABA (-0.10): chronic glucocorticoids suppress GABAergic
    //   tone (acute effects variable).
    // OX→GABA (-0.05): orexin excites wake-active BF GABA neurons but can
    //   raise GABA release elsewhere — net weak negative vs
    //   sleep-promoting GABA (was -0.10).
    // END→GABA (-0.15): SIGN FLIPPED — β-endorphin/MOR presynaptically
    //   inhibits GABA release, the classic disinhibition mechanism
    //   (Vaughan & Christie, Nature 1997; Capogna et al., J Physiol 1993);
    //   the old +0.10 had the sign backwards.
    // ACh→GABA (+0.10): SIGN FLIPPED — α4β2* nAChRs tonically drive GABA
    //   release in cortex/striatum/hippocampus (McClure-Begley et al.;
    //   Alkondon & Albuquerque, 2008); the old -0.10 had the sign
    //   backwards.
    // ECB→GABA (-0.15): CB1-mediated DSI — presynaptic GABA suppression
    //   is the best-known ECB effect (Kano et al., Physiol Rev 2009);
    //   raised from -0.10.
    // ADN→GABA (-0.05): A1 presynaptically inhibits GABA release; A2A
    //   excites VLPO GABA neurons — net weak negative (Arrigoni/
    //   Chamberlin) (was +0.10 — sign flipped).
    [
        -0.10, 0.10, -0.10, 0.10, 0.00, 0.15, -0.10, 0.15, -0.15, -0.10, -0.05, 0.10, -0.15, 0.05,
        0.10, -0.05, -0.10, 0.10,
    ],
    // GLU →  how others affect glutamate
    // GABA→GLU (-0.30): THE primary inhibitory brake — the strongest
    //   coupling in the matrix. GABA is the brain's main mechanism for
    //   controlling glutamatergic excitation; glutamate is ~1000× more
    //   concentrated than monoamines, so its regulation requires strong
    //   inhibition.
    // ADN→GLU (-0.15): A1R strongly inhibits evoked glutamate release
    //   presynaptically across cortex/hippocampus/spinal cord
    //   (Correia-de-Sá et al.; Latini & Pedata) (was 0 — the biggest
    //   single addition: A1 is a constitutive brake on GLU release).
    // ECB→GLU (-0.15): CB1 DSE presynaptic glutamate suppression (Kano
    //   et al., Physiol Rev 2009; Kofalvi, EJN 2007) (raised from -0.10).
    // GLU→GABA feedback: GLU drives GABA up (see GABA row) which then
    //   suppresses GLU — the E/I axis.
    // SRT→GLU (+0.10): SIGN FLIPPED — 5-HT2A raises glutamatergic EPSCs
    //   on PFC L5 pyramidal cells (Aghajanian & Marek, Brain Res 1999;
    //   Béïque et al., PNAS 2007); the old -0.10 had the sign backwards.
    // DA→GLU (-0.10): SIGN FLIPPED — D2R on corticostriatal terminals
    //   presynaptically inhibits GLU release ~50% (Maura et al., 1988;
    //   Bamford et al., 2004); the old +0.10 had the sign backwards.
    // NE→GLU (+0.10): α1-adrenoceptor induces EPSCs in PFC L5 pyramidal
    //   cells — parallels 5-HT2A (Marek & Aghajanian, JPET 1999).
    // ACh→GLU (+0.10): nicotinic/muscarinic presynaptic facilitation of
    //   glutamate release.
    // OXY→GLU (-0.10): OTR → interneuron GABA → GABAB suppresses
    //   excitatory transmission (lateral amygdala; J Neurophysiol 2020).
    // END→GLU (-0.10): MOR presynaptically inhibits glutamate release
    //   (PAG, some forebrain; Vaughan & Christie, 1997).
    // BDNF→GLU (+0.10): BDNF enhances glutamate release/AMPAR
    //   transmission (Lessmann; Carvalho et al.).
    // OX→GLU (+0.10): orexins increase presynaptic glutamate release
    //   probability (VTA; Borgland et al., EJN 2008).
    // EPI→GLU (+0.10): β-adrenergic/catecholamine enhancement of
    //   presynaptic glutamate release (CeA; Silberman lab).
    // MEL→GLU (-0.10): melatonin reduces glutamate release/excitability.
    // CORT→GLU (+0.05): acute glucocorticoid non-genomic rise in
    //   glutamate release probability (Karst & Joëls) (was 0).
    // HIST→GLU (+0.05): H1 excitatory on pyramidal neurons countered by
    //   H3 heteroreceptor inhibition of GLU release — net small
    //   (Haas & Panula, 2003) (was +0.10, lowered).
    // CRH→GLU (+0.05): CRF increases sEPSC frequency/presynaptic
    //   glutamate release (CeA; Silberman lab) (was 0).
    // VP→GLU (0.00): weak/indirect only.
    [
        -0.10, 0.10, 0.10, 0.10, -0.30, 0.00, 0.05, -0.10, -0.10, 0.05, -0.15, 0.10, -0.15, 0.00,
        0.05, 0.10, 0.10, -0.10,
    ],
    // CORT → how others affect cortisol
    // Production is owned by the HPA cascade (CRH→ACTH→CORT), which is
    // maturation-gated (SHRP). The matrix carries only documented
    // suppressive feedback plus two weak documented exceptions:
    // OX→CORT (+0.10): orexin-A directly stimulates cortisol from
    //   adrenocortical cells via OX1-R/adenylyl cyclase — a true
    //   extra-ACTH pathway (Spinazzi et al., JCEM 2001).
    // BDNF→CORT (+0.05): central BDNF activates HPA — icv BDNF raises
    //   ACTH/corticosterone (Givalois et al., Endocrinology 2004);
    //   SIGN FLIPPED from -0.10, kept weak.
    // GABA→CORT (-0.15): tonic GABAergic inhibition of PVN CRH neurons;
    //   GABA antagonists raise corticosterone (Endocrinology 118:360,
    //   1986) (raised from -0.10).
    // OXY→CORT (-0.10): oxytocin attenuates HPA responses to stress
    //   (Neumann; Uvnäs-Moberg reviews).
    // END→CORT (-0.10): opioids inhibit CRH/HPA axis.
    // ECB→CORT (-0.10): endocannabinoids tonically restrain HPA; CB1 KO/
    //   withdrawal elevates corticosterone (Hill & Tasker, Endocrinology
    //   2012).
    // MEL→CORT (-0.10): mt1 receptors on primate adrenal cortex directly
    //   inhibit ACTH-stimulated cortisol (Torres-Farfan et al., JCEM
    //   2003) (was 0 — direct adrenal effect).
    // ADN→CORT (-0.05): adenosine antagonist caffeine raises cortisol →
    //   endogenous adenosine mildly restrains the axis — weak (was 0).
    // SRT→CORT (0.00): 5-HT activates HPA via CRH/ACTH upstream —
    //   represented in the CRH row (SRT→CRH +0.10); a direct entry
    //   would double-count and bypass the maturation gate.
    // NE/EPI/GLU/ACh/HIST→CORT (0.00): act upstream through the gated
    //   cascade; direct entries would bypass SHRP.
    // DA/OXY-self/VP/CRH/OX-self (0.00): no documented direct mechanism.
    [
        0.00, 0.00, 0.00, 0.00, -0.15, 0.00, 0.00, -0.10, -0.10, 0.00, -0.05, 0.05, -0.10, 0.00,
        0.00, 0.10, 0.00, -0.10,
    ],
    // OXY →  how others affect oxytocin
    // GLU→OXY (+0.20): glutamate is THE excitatory driver of OT burst
    //   firing/release — AMPA-mediated, synergizes with NE (Parker &
    //   Crowley, Endocrinology 1993) (was 0 — biggest OXY omission).
    // DA→OXY (+0.10): dopamine facilitates OT release.
    // SRT→OXY (+0.10): 5-HT stimulates OT secretion; SSRI→OT.
    // NE→OXY (+0.10): SIGN FLIPPED — α1-adrenergic input excites
    //   magnocellular OT neurons, obligatory for the milk-ejection
    //   burst (Daftary et al., J Neurosci 1998; Crowley & Armstrong,
    //   Endocrinology 1993); the old -0.10 had the sign backwards.
    // GABA→OXY (+0.10): normally inhibitory, but GABA becomes excitatory
    //   on OT neurons in lactation — kept weak positive (Brussaard et
    //   al.; Israel et al.).
    // VP→OXY (+0.10): VP/OT cross-excitation in the magnocellular
    //   system.
    // BDNF→OXY (+0.10): BDNF supports magnocellular plasticity; modest
    //   evidence for release.
    // ACh→OXY (+0.05): nicotinic cholinergic stimulation of OT/AVP
    //   release — weak (was 0).
    // HIST→OXY (+0.05): central histamine stimulates OT secretion —
    //   weak (Kjaer et al.) (was 0).
    // CORT→OXY (-0.10): glucocorticoids inhibit OT secretion
    //   (dexamethasone blocks osmotic OT release, partly via CB1 —
    //   Ruginsk et al., 2012).
    // END→OXY (-0.10): SIGN FLIPPED — endogenous opioids tonically
    //   suppress OT release at neural-lobe terminals; naloxone raises OT
    //   up to 90% (Bicknell & Leng, Endocrinology 1988); the old +0.10
    //   had the sign backwards.
    // ECB→OXY (-0.10): CB1 activation inhibits OT release (THC suppresses
    //   milk ejection); CB1 mediates glucocorticoid inhibition of OT
    //   (Tasker lab, Endocrinology 2004) (was 0).
    // ADN→OXY (0.00), CRH→OXY (0.00), OX→OXY (0.00), EPI→OXY (0.00),
    //   MEL→OXY (0.00): no documented direct mechanism.
    [
        0.10, 0.10, 0.10, 0.05, 0.10, 0.20, -0.10, 0.00, -0.10, 0.05, 0.00, 0.10, -0.10, 0.10,
        0.00, 0.00, 0.00, 0.00,
    ],
    // END →  how others affect endorphin
    // CRH→END (0.00): CRH is the primary secretagogue for β-END, but
    //   that pathway is already owned by the maturation-gated
    //   POMC→ACTH→β-END co-release drive (ENDORPHIN_POMC_DRIVE *
    //   acth_level). A direct matrix entry would double-count and —
    //   because coupling is not maturation-gated — would let CRH raise
    //   endorphin during the SHRP, defeating the pituitary gate
    //   (tests/circulating_hormones.rs::endorphin_co_released_with_acth).
    // SRT→END (+0.10): 5-HT stimulates β-END release.
    // OXY→END (+0.10): oxytocin stimulates β-END release.
    // VP→END (+0.10): AVP potently stimulates hypothalamic/pituitary
    //   β-END release; required for the full CRH effect (Burns et al.,
    //   Endocrinology 1989) (was 0).
    // NE→END (+0.05): SIGN FLIPPED — β-adrenergic agonists stimulate
    //   β-END secretion from melanotrophs (isoprenaline-stimulated
    //   release canonical; Stack & Surprenant, J Physiol 1991); the old
    //   -0.10 had the sign backwards — weak positive.
    // GLU→END (+0.05): SIGN FLIPPED — glutamatergic input to arcuate POMC
    //   neurons is excitatory; the old -0.10 had the sign backwards —
    //   weak.
    // HIST→END (+0.05): histamine stimulates ACTH/β-END secretion —
    //   weak (Kjaer et al.) (was 0).
    // BDNF→END (+0.05): β-endorphin/exercise-opioid pathway correlates
    //   with BDNF — weak/indirect (lowered from +0.10).
    // ECB→END (+0.05): cannabinoids increase β-END release — part of
    //   cannabinoid analgesia — weak (was 0).
    // CORT→END (-0.10): glucocorticoid negative feedback on POMC.
    // DA→END (-0.10): SIGN FLIPPED — dopamine tonically inhibits β-END:
    //   D2 on intermediate-lobe melanotrophs; haloperidol raises plasma
    //   β-END, quinpirole cuts secretion 55% (Farah et al.,
    //   Endocrinology 1982; Stack & Surprenant, 1991); the old +0.10 had
    //   the sign backwards.
    // GABA→END (-0.10): SIGN FLIPPED — GABAergic mechanisms inhibit
    //   resting and stress-stimulated β-END; bicuculline raises,
    //   muscimol blocks (Petraglia et al., Endocrinology 1986); the old
    //   +0.10 had the sign backwards.
    // ADN→END (0.00), ACh→END (0.00), OX→END (0.00), EPI→END (0.00),
    //   MEL→END (0.00): insufficient evidence.
    // Note: MOR autoreceptor negative feedback (END→END) is real but the
    //   matrix skips i==j — not representable here.
    [
        -0.10, 0.10, 0.05, 0.00, -0.10, 0.05, -0.10, 0.10, 0.00, 0.05, 0.00, 0.05, 0.05, 0.10,
        0.00, 0.00, 0.00, 0.00,
    ],
    // HIST → how others affect histamine
    // OX→HIST (+0.20): direct OX2R excitation of TMN is the canonical
    //   orexin→arousal pathway; OX2R rescue in TMN rescues wakefulness
    //   (Eriksson et al., EJN 2001; Yamanaka et al., 2002; Mochizuki et
    //   al., PNAS 2011) (raised from +0.10 — dominant TMN drive).
    // GABA→HIST (-0.15): GABAergic VLPO/galanin input is the principal
    //   off-switch for TMN during sleep (Sherin et al., Science 1996)
    //   (raised from -0.10).
    // ADN→HIST (-0.15): A1R on TMN histaminergic neurons suppresses
    //   histamine release and promotes NREM sleep; caffeine works partly
    //   here (Oishi et al., PNAS 2008) (was 0 — major gap).
    // NE→HIST (+0.10): α1-adrenergic excitation of TMN neurons.
    // ACh→HIST (+0.10): cholinergic excitation of wake-active TMN.
    // GLU→HIST (+0.10): excitatory drive to TMN.
    // SRT→HIST (-0.10): 5-HT restrains TMN firing.
    // MEL→HIST (-0.10): melatonin suppresses histaminergic wake drive.
    // DA→HIST (+0.05): weak/modulatory — lowered from +0.10.
    // CORT→HIST (-0.05): glucocorticoids suppress histamine synthesis/
    //   release — weak-moderate (was 0).
    // END→HIST (-0.05): opioid sedation correlates with reduced
    //   histaminergic tone — weak (lowered from -0.10).
    // ECB→HIST (+0.05): CB1 agonists increase TMN histamine release —
    //   demonstrated (Cenni et al., EJN 2006) (was 0).
    // CRH→HIST (+0.05): stress/CRH raises brain histamine release —
    //   weak-moderate (was 0).
    // OXY→HIST (0.00), VP→HIST (0.00), EPI→HIST (0.00): no documented
    //   direct mechanism.
    [
        0.05, -0.10, 0.10, 0.10, -0.15, 0.10, -0.05, 0.00, -0.05, 0.00, -0.15, 0.00, 0.05, 0.00,
        0.05, 0.20, 0.00, -0.10,
    ],
    // ADN →  how others affect adenosine
    // ALL couplings zero: adenosine's level is owned by the dedicated
    // sleep-pressure mechanism (saturating Process-S accumulation
    // during wakefulness, glymphatic clearance during sleep), which the
    // generic update skips unconditionally. Literature confirms no
    // chemical in the set gates adenosine release directly — extracellular
    // adenosine arises from activity/metabolism-driven ATP breakdown
    // (ectonucleotidases) and ENTs, exactly what the arousal-scaled
    // accumulation already models. CORT→ADN (+0.05) was considered —
    // glucocorticoids enhance astrocytic ATP release (Koyanagi et al.,
    // Nat Commun 2017) — but it double-counts the activity pathway;
    // left at 0.
    [
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.00,
    ],
    // BDNF → how others affect BDNF
    // GLU→BDNF (+0.15): the canonical driver — activity-dependent BDNF
    //   expression/secretion via NMDA/AMPA/mGluR → Ca²⁺ → CaMK/MAPK/
    //   CREB (promoter IV) (raised from +0.10).
    // CORT→BDNF (-0.20): chronic stress suppresses BDNF — THE key
    //   mechanism by which stress impairs learning and memory.
    //   Corticosterone downregulates BDNF mRNA; GR–TrkB interaction
    //   disrupts BDNF signaling (Numakawa et al., PNAS 2009).
    // SRT→BDNF (+0.10): the antidepressant mechanism — serotonin is a
    //   primary BDNF supporter. SSRIs raise SRT → raise BDNF →
    //   neuroplasticity → depression recovery; fluoxetine effect
    //   abolished by CREB ablation.
    // NE→BDNF (+0.10): desipramine (NRI) increases BDNF mRNA in
    //   cortex/hippocampus, reversing corticosterone suppression.
    // DA→BDNF (+0.10): activity/D1-Ca²⁺-CREB coupling — weaker direct
    //   evidence than GLU/5-HT but reasonable.
    // ACh→BDNF (+0.10): muscarinic Gq → Ca²⁺/CREB; cholinergic
    //   enhancement of BDNF documented in hippocampal plasticity.
    // OXY→BDNF (+0.10): oxytocin→TrkB/BDNF facilitation in social/
    //   hippocampal plasticity — moderate.
    // GABA→BDNF (-0.05): adult GABA is inhibitory → reduces
    //   activity-dependent BDNF; the depolarizing-GABA→BDNF pathway
    //   exists only in development (Berninger et al., Development 1995)
    //   (was 0).
    // END→BDNF (+0.05): β-endorphin/exercise-opioid pathway correlates
    //   with BDNF — weak/indirect (lowered from +0.10).
    // MEL→BDNF (+0.05): melatonin restores hippocampal BDNF and
    //   reverses sleep-deprivation loss (Zhang et al.; PMC4992538)
    //   (was 0).
    // HIST→BDNF (0.00), ADN→BDNF (0.00), ECB→BDNF (0.00), VP→BDNF
    //   (0.00), CRH→BDNF (0.00), OX→BDNF (0.00), EPI→BDNF (0.00): no
    //   documented direct regulation.
    [
        0.10, 0.10, 0.10, 0.10, -0.05, 0.15, -0.20, 0.10, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.05,
    ],
    // ECB → how others affect endocannabinoids
    // eCB synthesis is on-demand from postsynaptic depolarization
    // (Ca²⁺ → NAPE-PLD for AEA; Gq→PLCβ→DAG→DAGLα for 2-AG). Any
    // Gq-coupled receptor on the postsynaptic cell drives 2-AG
    // production — that is the coupling logic:
    // GLU→ECB (+0.15): group I mGluR (Gq) → PLC → 2-AG via DAGLα; NMDA
    //   Ca²⁺ → AEA — best-documented chemical trigger (Jung et al.,
    //   2005/2007) (raised from +0.10).
    // ACh→ECB (+0.10): muscarinic (Gq) activation evokes 2-AG-mediated
    //   retrograde suppression (Straiker & Mackie, 2007) (was 0).
    // NE→ECB (+0.10): α1-adrenergic (Gq) receptors elevate 2-AG (Turu et
    //   al., 2009) (was 0).
    // DA→ECB (+0.10): D2 activation enhances striatal eCB release —
    //   required for eCB-LTD/LTP (Giuffrida et al., 1999; Kreitzer &
    //   Malenka, 2007).
    // CORT→ECB (+0.10): membrane glucocorticoid receptor rapidly recruits
    //   eCB synthesis/release — fast negative feedback on PVN (Di et al.).
    // OX→ECB (+0.10): OX1R (Gq/PLC/DAGL) directly triggers 2-AG synthesis;
    //   CB1–OX1 heteromers documented (Ho et al., 2011).
    // OXY→ECB (+0.05): oxytocin triggers eCB release from magnocellular
    //   neurons → retrograde EPSC inhibition — weak (Hirasawa et al.)
    //   (was 0).
    // VP→ECB (+0.05): V1 receptors (Gq) elevate 2-AG — weak (Turu et al.,
    //   2009) (was 0).
    // GABA→ECB (-0.05): SIGN FLIPPED — GABA hyperpolarizes the
    //   postsynaptic cell → lowers Ca²⁺ → less eCB synthesis; no
    //   mechanism for GABA promoting eCB production (the documented
    //   direction is eCB→GABA via CB1 DSI); the old +0.10 had the sign
    //   backwards.
    // SRT→ECB (0.00), END→ECB (0.00), HIST→ECB (0.00), ADN→ECB (0.00),
    //   BDNF→ECB (0.00), CRH→ECB (0.00), EPI→ECB (0.00), MEL→ECB (0.00):
    //   no documented effect on eCB synthesis.
    [
        0.10, 0.00, 0.10, 0.10, -0.05, 0.15, 0.10, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.00,
        0.10, 0.00, 0.00,
    ],
    // VP → how others affect vasopressin
    // GLU→VP (+0.15): glutamate is the dominant excitatory afferent to
    //   SON/PVN magnocellular neurons; drives AVP release during osmotic
    //   challenge (PMC3852704) (was 0 — biggest VP addition).
    // HIST→VP (+0.15): histamine (H1+H2) stimulates AVP secretion;
    //   dehydration-induced AVP release depends on hypothalamic
    //   histaminergic neurons (Endocrinology 1994) (was 0).
    // GABA→VP (-0.15): GABA-A/GABA-B inhibition of vasopressin MNCs;
    //   mediates baroreceptor suppression; preferentially inhibits AVP
    //   vs OT neurons (Li & Stern, J Neuroendocrinol 2004) (was 0).
    // DA→VP (+0.10): dopamine releases AVP dose-dependently from
    //   hypothalamus (Wagner et al., 1978).
    // SRT→VP (+0.10): 5-HT increases AVP mRNA in PVN and plasma AVP —
    //   mediates the vasopressin stress response (Jørgensen et al., J
    //   Neuroendocrinol 2003; Vacher et al., J Neurosci 2002) (was 0).
    // NE→VP (+0.10): NE/EPI icv stimulate AVP release (partly via
    //   histaminergic intermediates) — classic AVP drive (Endocrinology
    //   140:3713, 1999) (was 0).
    // ACh→VP (+0.10): acetylcholine stimulates AVP release at
    //   hypothalamic/pituitary levels — cholinergic osmosensory pathway
    //   (Wagner et al., J Endocrinol Invest) (was 0).
    // EPI→VP (+0.10): E stimulates AVP secretion centrally
    //   (Endocrinology 140:3713).
    // CORT→VP (-0.15): SIGN FLIPPED — glucocorticoid negative feedback
    //   selectively suppresses parvocellular AVP transcription, more
    //   sensitive than CRH; stress-induced corticosterone rapidly
    //   inhibits AVP hnRNA (Kovacs et al.; PMC6772698); the old +0.10 had
    //   the sign backwards.
    // OXY→VP (+0.05): AVP and OXY are made by separate MNC populations;
    //   OT's paracrine effect on AVP MNCs is weaker/mixed — lowered from
    //   +0.10.
    // END→VP (0.00), ADN→VP (0.00), BDNF→VP (0.00), ECB→VP (0.00),
    //   CRH→VP (0.00 — parvocellular co-secretion is already covered by
    //   the dedicated VASOPRESSIN_CRH_DRIVE term), OX→VP (0.00),
    //   MEL→VP (0.00): no documented direct mechanism.
    [
        0.10, 0.10, 0.10, 0.10, -0.15, 0.15, -0.15, 0.05, 0.00, 0.15, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.10, 0.00,
    ],
    // CRH → how others affect CRH
    // PVN CRH neurons receive massive glutamatergic and noradrenergic
    // drive — the literature reweighting adds the documented excitatory
    // inputs (all deviation-gated, so only suprabasal arousal engages
    // them) while keeping the suppressive feedback:
    // GLU→CRH (+0.15): glutamate is the dominant fast excitatory drive
    //   to PVN CRH neurons (was 0 — biggest CRH addition).
    // NE→CRH (+0.15): α1-adrenergic excitation of PVN CRH neurons —
    //   canonical stress drive (Daftary et al., J Neurosci 1998) (was 0).
    // SRT→CRH (+0.10): serotonin depolarizes PVN CRH neurons via 5-HT2C
    //   — ~half of CRH neurons coexpress the receptor, and 5-HT2C
    //   knockout blunts 5-HT-evoked CRH/corticosterone release (Heisler
    //   et al., J Neurosci 2007); 5-HT1A/2A agonists raise
    //   corticosterone, as do SSRIs acutely.
    // ACh→CRH (+0.10): cholinergic activation of the HPA axis — nicotinic
    //   stimulation reliably raises CRH/corticosterone (was 0).
    // HIST→CRH (+0.10): histamine (H1) stimulates ACTH/corticosterone
    //   via PVN — moderate (Kjaer et al.) (was 0).
    // OX→CRH (+0.10): orexin-A activates PVN CRH neurons — stress→arousal
    //   pathway (was 0).
    // VP→CRH (+0.05): AVP potentiates CRH action at the pituitary (V1b)
    //   via parvocellular co-secretion — weak direct level coupling
    //   (was 0).
    // GABA→CRH (-0.15): tonic GABAergic inhibition of PVN CRH neurons;
    //   GABA antagonists raise corticosterone (Endocrinology 118:360,
    //   1986) (raised from -0.10).
    // CORT→CRH (-0.10): glucocorticoid negative feedback on PVN CRH
    //   neurons.
    // OXY→CRH (-0.10): oxytocin attenuates HPA — PVN OXT inhibits CRH
    //   release (Neumann; Uvnäs-Moberg reviews).
    // END→CRH (-0.10): opioids inhibit CRH release — HPA suppression
    //   (was 0).
    // ECB→CRH (-0.10): endocannabinoids tonically restrain HPA; CB1 on
    //   PVN (Hill & Tasker, Endocrinology 2012).
    // ADN→CRH (-0.05): A1 agonist abolishes CRH release in vitro — weak
    //   inhibitory tone (was 0).
    // MEL→CRH (-0.05): melatonin suppresses CRH — weak/indirect (was 0).
    // DA→CRH (0.00), BDNF→CRH (0.00), EPI→CRH (0.00): no documented
    //   direct mechanism.
    [
        0.00, 0.10, 0.15, 0.10, -0.15, 0.15, -0.10, -0.10, -0.10, 0.10, -0.05, 0.00, -0.10, 0.05,
        0.00, 0.10, 0.00, -0.05,
    ],
    // OX (orexin) → how others affect orexin
    // CRH→OX (+0.15): CRF-R1 directly depolarizes orexin neurons —
    //   stress→arousal pathway (Watanabe et al.; Fekete et al.) (was 0 —
    //   strongest new OX drive).
    // GLU→OX (+0.15): glutamatergic excitation of orexin neurons —
    //   arousal drive (raised from +0.10).
    // OXY→OX (+0.10): oxytocin directly depolarizes orexin neurons —
    //   reciprocal social/arousal loop (Yamanaka et al., 2006) (was 0).
    // ACh→OX (+0.10): cholinergic excitation of orexin neurons —
    //   arousal.
    // VP→OX (+0.10): AVP excites orexin neurons — arousal/stress.
    // GABA→OX (-0.15): VLPO sleep-promoting GABA/galanin neurons are the
    //   principal inhibitory input — the sleep switch (Saper et al.)
    //   (raised from -0.10).
    // NE→OX (-0.15): α2-adrenoceptor hyperpolarization of orexin neurons
    //   — raised from -0.10 (Li & van den Pol, J Neurosci 2005).
    // EPI→OX (-0.15): α2-adrenoceptor hyperpolarization, same as NE —
    //   adrenaline is the most potent α2 agonist among the catecholamines
    //   here (raised from -0.10).
    // DA→OX (-0.10): catecholamines HYPERPOLARIZE orexin neurons via
    //   α2-adrenoceptors (Li & van den Pol, J Neurosci 2005; Yamanaka et
    //   al., J Neurophysiol 2006) — the arousal loop is negative feedback.
    // SRT→OX (-0.10): serotonin inhibits orexin neurons via 5-HT1A —
    //   promotes sleep onset (Muraki et al., 2004).
    // ADN→OX (-0.10): adenosine inhibits orexin neurons via A1 — the
    //   sleep switch (Liu & Gao, 2007).
    // ECB→OX (-0.10): stress reduction / CB1 modulation of orexin.
    // MEL→OX (-0.10): melatonin pushes the sleep-wake switch toward
    //   sleep.
    // CORT→OX (0.00): literature shows glucocorticoids do NOT suppress
    //   orexin — they increase prepro-orexin mRNA; no coupling.
    // HIST→OX (0.00): TMN histamine has no measurable effect on orexin
    //   neurons (SLEEP 2019, zsy183) — orexin excites the TMN (OX2R),
    //   not the reverse.
    // END→OX (0.00), BDNF→OX (0.00): no documented direct mechanism.
    [
        -0.10, -0.10, -0.15, 0.10, -0.15, 0.15, 0.00, 0.10, 0.00, 0.00, -0.10, 0.00, -0.10, 0.10,
        0.15, 0.00, -0.15, -0.10,
    ],
    // EPI (epinephrine) → how others affect epinephrine
    // ACh→EPI (+0.30): preganglionic cholinergic stimulation of adrenal
    //   medulla — THE trigger for catecholamine release (nicotinic
    //   nAChR on chromaffin cells) (raised from +0.10 — axis-defining).
    // NE→EPI (+0.10): sympathetic chain.
    // GLU→EPI (+0.10): excitatory drive to preganglionic sympathetic
    //   neurons.
    // CORT→EPI (+0.10): PNMT enzyme induction — glucocorticoids induce
    //   phenylethanolamine N-methyltransferase.
    // CRH→EPI (+0.10): sympathetic stress pathway — CRH activates
    //   adrenal/sympathetic outflow.
    // OX→EPI (+0.10): orexin drives sympathetic activation → adrenal
    //   medulla.
    // VP→EPI (+0.10): AVP potentiates sympathetic/catecholamine release.
    // HIST→EPI (+0.05): histamine stimulates catecholamine release —
    //   weak (was 0).
    // ADN→EPI (-0.10): A2b/A1 adenosine inhibits adrenal medullary
    //   catecholamine release (was 0).
    // DA→EPI (-0.05): D2 autoreceptors on chromaffin cells inhibit
    //   catecholamine release — weak (was 0).
    // SRT→EPI (-0.05): 5-HT inhibits adrenal medullary catecholamine
    //   release via 5-HT1 — weak inhibitory (was 0; sign corrected —
    //   5-HT is inhibitory at the chromaffin cell, not excitatory).
    // MEL→EPI (-0.05): melatonin suppresses catecholamine release —
    //   weak pineal-sympathetic antagonism (was 0).
    // OXY→EPI (0.00), END→EPI (0.00), BDNF→EPI (0.00), ECB→EPI (0.00):
    //   no documented direct mechanism.
    [
        -0.05, -0.05, 0.10, 0.30, -0.10, 0.10, 0.10, 0.00, 0.00, 0.05, -0.10, 0.00, 0.00, 0.10,
        0.10, 0.10, 0.00, -0.05,
    ],
    // MEL (melatonin) → how others affect melatonin
    // Melatonin is primarily driven by the circadian oscillator (SCN)
    // via the dedicated secretion/clearance pool. Wake-promoting
    // signals suppress it:
    // CORT→MEL (-0.10): glucocorticoids suppress melatonin — stress→
    //   insomnia.
    // OX→MEL (-0.10): orexin suppresses melatonin — wake signal.
    // GABA→MEL (-0.10): functional GABA-A receptors on pinealocytes
    //   inhibit melatonin synthesis (was 0).
    // NE→MEL (0.00): at the pinealocyte the sign is the OPPOSITE of the
    //   old entry — nocturnal sympathetic NE release is the obligate
    //   drive for melatonin synthesis (SCG β1/α1 → cAMP → AANAT; Klein,
    //   Ann NY Acad Sci 2007). The model's NE scalar is locus-coeruleus
    //   arousal NE, a different pool, and the SCN envelope already
    //   encodes the real drive, so no coupling.
    // SRT→MEL (0.00): the serotonin→melatonin precursor
    //   relationship is carried by the pinealocyte's own synthesis
    //   envelope.
    // All other sources (0.00): no documented direct mechanism.
    [
        0.00, 0.00, 0.00, 0.00, -0.10, 0.00, -0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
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
/// ## Layout (2584 bytes)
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
///2416    _reserved_v6      [u8; 164]                 164
///2580    _pad_tail          [u8; 4]                   4
///2584    TOTAL                                  2584 bytes
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NeurochemicalVector {
    /// Per-chemical dynamic state, indexed by chemical `INDEX` discriminant.
    pub chemicals: [Neurochemical; NEUROCHEMICAL_COUNT],
    /// The coupling matrix — how each chemical influences each other.
    /// This is plastic: the dynamics engine may modify it over time
    /// (metaplasticity).
    pub coupling_matrix: CouplingMatrix,
    /// Cached effective levels (level × receptor_sensitivity ×
    /// desensitization × internalization, plus phasic boost for DA/SRT).
    /// Recomputed by [`NeurochemicalVector::recompute_derived`].
    pub effective_levels: [f32; NEUROCHEMICAL_COUNT],
    /// Overall affective tone — weighted mean of effective levels.
    pub global_tone: f32,
    /// Arousal axis \[0,1\]: high = alert, low = drowsy.
    pub arousal: f32,
    /// Valence axis [-1,+1]: positive = good, negative = bad.
    pub valence: f32,
    /// Plasticity gate \[0,1\]: how capable the system is of forming
    /// new memories right now. Derived from BDNF and cortisol.
    /// High BDNF + low cortisol = high plasticity.
    /// Low BDNF or high cortisol = low plasticity.
    pub plasticity_gate: f32,
    /// GABA-A allosteric modulation factor [0.0, 1.0].
    /// When > 0, enhances GABA sensitivity (benzodiazepine-like effect).
    /// The effective GABA level is multiplied by (1 + this * 0.5).
    /// This field is reserved for future IPC-driven pharmacological
    /// modulation (e.g., modeling benzodiazepine administration).
    /// It is not currently driven by any daemon dynamics — the Python
    /// cognitive mind boosts GABA directly via impulses instead.
    pub gaba_a_allosteric: f32,
    /// BDNF recovery rate after stress. This field is a schema-reserved
    /// placeholder — the actual rate used by the dynamics comes from
    /// `NeuroTickParams::bdnf_recovery_rate`, not this vector field.
    /// Kept in the schema for backward compatibility and future
    /// per-chemical recovery rate customization.
    pub bdnf_recovery_rate: f32,
    /// ACTH (adrenocorticotropic hormone) level [0.0, 1.0].
    /// Intermediate in the HPA axis cascade: CRH → ACTH → cortisol.
    /// CRH drives ACTH production with a delay; ACTH drives cortisol
    /// release with a delay; cortisol provides negative feedback to CRH.
    /// This replaces direct cortisol manipulation with a biologically
    /// accurate cascade through the pituitary intermediate.
    pub acth_level: f32,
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
    /// Alignment padding to reach the reserved block at offset 2416.
    pub _pad: [u8; 2],
    /// Reserved block — schema v6 appended a 164-byte metabolic tail
    /// here; the mechanism was later removed and the slot is kept so
    /// the universal layout does not move. Always zero, never read.
    pub _reserved_v6: [u8; 164],
    /// Tail padding: `Neurochemical` carries a u64 timestamp, so this
    /// vector is 8-byte aligned and 2416 + 164 = 2580 rounds up to
    /// 2584 bytes.
    pub _pad_tail: [u8; 4],
}

impl NeurochemicalVector {
    /// Initialise all chemicals at default baselines with the default
    /// coupling matrix.
    pub fn new(now_ms: u64) -> Self {
        let mut chemicals = [Neurochemical {
            last_shift_at: 0,
            level: 0.0,
            baseline: 0.0,
            receptor_sensitivity: 0.0,
            velocity: 0.0,
            receptor_subtypes: [0.0; 2],
            desensitization_factor: 0.0,
            internalization_factor: 0.0,
            tonic_level: 0.0,
            phasic_level: 0.0,
            vesicular_pool: 0.0,
            id: 0,
            _pad: [0; 3],
        }; NEUROCHEMICAL_COUNT];

        for (i, chem) in chemicals.iter_mut().enumerate() {
            *chem = Neurochemical::new(i, now_ms);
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
            acth_level: 0.0,
            // Placeholder phase (~07:12, early morning) for direct
            // construction (tests, tools). The production birth path
            // (`MmapState::create`) anchors this to the wall clock via
            // `set_circadian_phase` — see `local_phase_of_day` there.
            circadian_phase: 0.3,
            circadian_dt: 1.0 / (24.0 * 3600.0 * 10.0), // 24h in 100 ms steps
            emergent_phase: MentalPhase::Active as u8,
            active_region: 0, // default
            _pad: [0; 2],
            _reserved_v6: [0; 164],
            _pad_tail: [0; 4],
        };
        vec.recompute_derived();
        vec
    }

    // ─── Accessors ───────────────────────────────────────────────

    /// Apply an impulse to a named chemical.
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
    /// accumulation rate two orders of magnitude over, leaving every
    /// NREM episode staged N1. Tiredness is resisted through the
    /// alerting transmitters (ACh, histamine, NE, orexin), never by
    /// editing the homeostat.
    pub fn apply_impulse(&mut self, id: usize, magnitude: f32, now_ms: u64) {
        if id == crate::neurochemical::adenosine::INDEX && magnitude < 0.0 {
            return;
        }
        if let Some(chem) = self.get_mut(id) {
            chem.apply_impulse(magnitude, now_ms);
        }
    }

    /// Gently couple physical ion driving forces (`IonChemicalDrive`) into
    /// the neurochemical state using first-order exponential relaxation.
    ///
    /// Opposites remain balanced:
    /// - Ca²⁺ / depolarization (`glutamate_release`) ↔ Cl⁻ / KCC2 (`gaba_efficacy`).
    /// - Ca²⁺ plasticity modulator (`plasticity_gain`) gently tracks BDNF.
    ///
    /// `adenosine_load` is deliberately *not* applied here: adenosine is a
    /// slow homeostat whose level Process S owns on both arms of the
    /// cycle. Metabolic load enters through
    /// [`NeuroTickParams::adenosine_metabolic_load`], which scales the
    /// Process-S production rate `r'` — the correct timescale for a
    /// retaliatory metabolite, and the only channel that respects the
    /// accumulation asymptote and sleep-gated clearance.
    pub fn apply_ion_drive(&mut self, drive: super::ions::IonChemicalDrive, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let k = 1.0 - (-dt * 0.05).exp();
        let balance = (drive.glutamate_release - drive.gaba_efficacy).clamp(-1.0, 1.0);
        if let Some(glu) = self.get_mut(crate::neurochemical::glutamate::INDEX) {
            glu.level = (glu.level + k * balance.max(0.0) * 0.1).clamp(0.0, 1.0);
        }
        if let Some(gaba) = self.get_mut(crate::neurochemical::gaba::INDEX) {
            gaba.level = (gaba.level + k * (-balance).max(0.0) * 0.1).clamp(0.0, 1.0);
        }
        if let Some(bdnf) = self.get_mut(crate::neurochemical::bdnf::INDEX) {
            bdnf.level =
                (bdnf.level + k * (drive.plasticity_gain - bdnf.level) * 0.05).clamp(0.0, 1.0);
        }
    }

    /// Get a chemical by index, mutably.
    pub fn get_mut(&mut self, id: usize) -> Option<&mut Neurochemical> {
        if id < NEUROCHEMICAL_COUNT && self.chemicals[id].id == id as u8 {
            Some(&mut self.chemicals[id])
        } else {
            None
        }
    }

    /// Get a chemical by array index, mutably, **without** checking the
    /// `id` field.
    ///
    /// This is the correct accessor for schema migration: when an older
    /// binary zeroed a chemical slot, its `id` field is `0` (Dopamine's
    /// discriminant), not the expected chemical `INDEX`. The
    /// [`get_mut`](Self::get_mut) id-guard would return `None` for such
    /// slots, leaving them uninitialised. This method bypasses the
    /// id-guard and trusts the caller's index, which is safe because
    /// Each module `INDEX` is a `usize` with stable discriminants and
    /// the `chemicals` array is ordered by discriminant — so
    /// `id as usize` is always the correct array position.
    ///
    /// # Safety (invariant)
    ///
    /// The caller must ensure `idx < NEUROCHEMICAL_COUNT`. This is
    /// guaranteed when `idx` is derived from a valid
    /// the module `INDEX` const.
    pub fn get_mut_by_index(&mut self, idx: usize) -> Option<&mut Neurochemical> {
        if idx < NEUROCHEMICAL_COUNT {
            Some(&mut self.chemicals[idx])
        } else {
            None
        }
    }

    /// Get a chemical by index.
    pub fn get(&self, id: usize) -> Option<&Neurochemical> {
        if id < NEUROCHEMICAL_COUNT && self.chemicals[id].id == id as u8 {
            Some(&self.chemicals[id])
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
    /// [`NeurochemicalVector::recompute_derived`](Self::recompute_derived) has been called.
    /// Previously this method omitted the phasic boost for DA and SRT,
    /// causing [`sync_neurochemistry_to_state`](super::core_state::GenesisCoreState::sync_neurochemistry_to_state)
    /// — which drives memory gating weights — to miss reward burst
    /// (DA phasic → D1) and excitatory serotonin (SRT phasic → 5-HT2A)
    /// signals that the coupling matrix and arousal/valence equations
    /// already saw via `effective_levels[]`.
    pub fn effective(&self, id: usize) -> f32 {
        let chem = match self.get(id) {
            Some(c) => c,
            None => return 0.0,
        };
        let base = chem.subtype_effective_level();
        match id {
            crate::neurochemical::gaba::INDEX => {
                // Allosteric modulation: benzodiazepine-like enhancement
                // of GABA-A sensitivity. When gaba_a_allosteric > 0,
                // GABA's effective level is multiplied by (1 + allosteric * 0.5).
                crate::state::sanitize::finite_or(base * (1.0 + self.gaba_a_allosteric * 0.5), base)
            }
            crate::neurochemical::dopamine::INDEX => {
                // Phasic burst activates low-affinity D1 (excitatory)
                // receptors, adding signaling beyond the tonic baseline.
                let d1_weight = chem.receptor_subtypes[0];
                crate::state::sanitize::finite_or(base + chem.phasic_level * d1_weight * 0.3, base)
            }
            crate::neurochemical::serotonin::INDEX => {
                // Phasic burst activates low-affinity 5-HT2A (excitatory)
                // receptors, adding signaling beyond the tonic baseline.
                let ht2a_weight = chem.receptor_subtypes[1];
                crate::state::sanitize::finite_or(
                    base + chem.phasic_level * ht2a_weight * 0.2,
                    base,
                )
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
            baselines[i] = self.chemicals[i].baseline;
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
    /// - 0.125–0.28 (03:00–06:43): steep anticipatory rise, peaking
    ///   within ~45 min of the 06:00 wake anchor — the cortisol
    ///   awakening response (CAR), which peaks 30–45 min after
    ///   habitual wake (Pruessner et al., 1997; Wilhelm et al.,
    ///   J Neuroendocrinol 2007). The old acrophase at 09:00 (phase
    ///   0.375) put the peak ~3 h after the wake anchor; measured
    ///   circadian cortisol peaks within ~1 h of waking, not at
    ///   mid-morning.
    /// - 0.28–0.55 (06:43–13:12): decline from the morning peak
    ///   toward the quiescent tail.
    /// - 0.55–1.00 (13:12–24:00): slow tail back to the nadir.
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
            let t = crate::state::sanitize::finite_or(t, 0.0);
            t * t * (3.0 - 2.0 * t)
        };
        const NADIR: f32 = 0.2;
        const TAIL: f32 = 0.35;
        // Acrophase: 0.28 = 06:43 — the CAR peak, ~45 min after the
        // 06:00 wake anchor (Pruessner et al., 1997).
        const PEAK_PHASE: f32 = 0.28;
        if phase < 0.125 {
            NADIR
        } else if phase < PEAK_PHASE {
            // Pre-waking surge: 03:00–06:43
            NADIR + (1.0 - NADIR) * smoothstep((phase - 0.125) / (PEAK_PHASE - 0.125))
        } else if phase < 0.55 {
            // Morning decline: 06:43–13:12
            1.0 - (1.0 - TAIL) * smoothstep((phase - PEAK_PHASE) / (0.55 - PEAK_PHASE))
        } else {
            // Quiescent tail: 13:12–24:00
            TAIL - (TAIL - NADIR) * smoothstep((phase - 0.55) / 0.45)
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
    pub fn circadian_baseline_modifier(&self, id: usize) -> f32 {
        let phase = self.circadian_phase;
        let two_pi = 2.0 * core::f32::consts::PI;
        match id {
            // Cortisol: NO baseline modulation. The circadian rhythm
            // is driven on the secretion side — `hpa_circadian_factor`
            // scales the basal ACTH drive, so cortisol's daily profile
            // emerges from the production/clearance equilibrium. A
            // baseline modifier here created a constant floor that
            // suppressed BDNF and blocked learning.
            crate::neurochemical::dopamine::INDEX => {
                // Daytime elevation: sin peaks at noon (phase 0.5)
                1.0 + 0.15 * (two_pi * (phase - 0.25)).sin()
            }
            crate::neurochemical::serotonin::INDEX => {
                // Serotonin is converted to melatonin at night
                let mel_fac = self.melatonin_factor();
                1.0 - 0.10 * mel_fac
            }
            crate::neurochemical::histamine::INDEX => {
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
                let mel = self.chemicals[crate::neurochemical::melatonin::INDEX].level;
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
            let id = chem.id as usize;
            let base = match id {
                crate::neurochemical::gaba::INDEX => {
                    let b = chem.subtype_effective_level();
                    crate::state::sanitize::finite_or(b * (1.0 + self.gaba_a_allosteric * 0.5), b)
                }
                _ => chem.subtype_effective_level(),
            };
            // Phasic boost: for DA, phasic activates D1 (excitatory);
            // for SRT, phasic activates 5-HT2A (excitatory).
            // The boost is proportional to phasic_level × subtype weight.
            self.effective_levels[i] = match id {
                crate::neurochemical::dopamine::INDEX => {
                    let d1_weight = chem.receptor_subtypes[0];
                    crate::state::sanitize::finite_or(
                        base + chem.phasic_level * d1_weight * 0.3,
                        base,
                    )
                }
                crate::neurochemical::serotonin::INDEX => {
                    let ht2a_weight = chem.receptor_subtypes[1];
                    crate::state::sanitize::finite_or(
                        base + chem.phasic_level * ht2a_weight * 0.2,
                        base,
                    )
                }
                _ => base,
            };
        }

        let eff = |id: usize| -> f32 { self.effective_levels[id] };

        // Arousal equation with orexin, epinephrine, and bistable flip-flop.
        //
        // The brain's sleep-wake system is a bistable flip-flop:
        // - Arousal promoters (orexin, histamine, NE, DA, ACh, EPI) push UP
        // - Sleep promoters (GABA, adenosine) push DOWN
        // - Orexin is the key stabilizer of the flip-flop (excites
        //   histamine and NE; the catecholamine return legs inhibit
        //   it, and sleep promoters — GABA, adenosine, melatonin —
        //   oppose it)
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
        let ne = eff(crate::neurochemical::norepinephrine::INDEX);
        let hist = eff(crate::neurochemical::histamine::INDEX);
        let da = eff(crate::neurochemical::dopamine::INDEX);
        let ach = eff(crate::neurochemical::acetylcholine::INDEX);
        let gaba = eff(crate::neurochemical::gaba::INDEX);
        let adn = eff(crate::neurochemical::adenosine::INDEX);
        let orexin = eff(crate::neurochemical::orexin::INDEX);

        // Circadian wake drive (Process C in the two-process model of
        // sleep, Borbély 1982). The SCN provides a wake-promoting signal
        // that counteracts homeostatic sleep pressure (adenosine) during
        // the day. Without this, the system has Process S (adenosine
        // accumulation) but no Process C, so it cannot maintain
        // wakefulness during the day even with healthy neurochemicals.
        //
        // The drive follows a sinusoidal rhythm that peaks at midday
        // (phase 0.5) and is near zero during the biological night,
        // with the documented midafternoon dip (the post-lunch dip,
        // phase ~0.625 — see CIRCADIAN_DIP_DEPTH) carved out of the
        // day side. It is scaled by 0.30 so that at peak it contributes
        // +0.30 to net_drive — enough to counteract moderate adenosine
        // levels during the day while still allowing high sleep
        // pressure or nighttime melatonin to overcome it.
        let circadian_wake = 0.30
            * (1.0 + (core::f32::consts::PI * 2.0 * (self.circadian_phase - 0.25)).sin())
            / 2.0
            * (1.0
                - CIRCADIAN_DIP_DEPTH
                    * (-((self.circadian_phase - CIRCADIAN_DIP_PHASE).powi(2))
                        / (2.0 * CIRCADIAN_DIP_SIGMA * CIRCADIAN_DIP_SIGMA))
                        .exp());
        let epi = eff(crate::neurochemical::epinephrine::INDEX);

        let arousal_promoters =
            ne * 0.20 + hist * 0.15 + da * 0.15 + ach * 0.15 + orexin * 0.20 + epi * 0.10;
        // Melatonin is a hormonal sleep-promoter (MT1/MT2 receptor
        // activation) and supplements the direct GABA/adenosine sleep
        // drive, especially at the circadian night.
        let mel = eff(crate::neurochemical::melatonin::INDEX);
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
        // waking at about 0.25, 0.48 and 0.78 on the measured stage means —
        // NREM still deep below the N1 descent gate (0.35), LC at the
        // switch threshold still above the drowsy gate (0.52). Those
        // bands were never sourced, so the REM level is open: it should
        // be checked against an EEG reference.
        // Without the network, the Wilson-Cowan equation is used, unchanged.
        let arousal_target = match network {
            Some(net) => {
                // Align arousal with sleep-wake network threshold:
                // LC at SLEEP_THRESHOLD (4.0 Hz / 6.0 Hz = 0.667) should
                // produce arousal above DROWSY_AROUSAL_GATE (0.52).
                // Formula: 0.15 + 0.65 * lc + 0.25 * rem
                // At lc=0.667: arousal = 0.15 + 0.65*0.667 = 0.58 > 0.52 ✓
                crate::state::sanitize::finite_or(0.15 + 0.65 * net.lc + 0.25 * net.rem, 0.0)
            }
            None => crate::state::sanitize::finite_or(sigmoid(total_input), 0.0),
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
        self.arousal = crate::state::sanitize::finite_or(self.arousal, 0.0);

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
        let da = eff(crate::neurochemical::dopamine::INDEX);
        let srt = eff(crate::neurochemical::serotonin::INDEX);
        let oxy = eff(crate::neurochemical::oxytocin::INDEX);
        let end = eff(crate::neurochemical::endorphin::INDEX);
        let cort = eff(crate::neurochemical::cortisol::INDEX);
        let glu = eff(crate::neurochemical::glutamate::INDEX);
        let ne = eff(crate::neurochemical::norepinephrine::INDEX);

        let glu_excess = (glu - 0.70).max(0.0);
        let da_srt_synergy = da * srt * 0.10;
        // Cortisol's valence drag and plasticity suppression are written
        // for a hormone on its full [0, 1] range; the substrate's
        // reachable envelope is ~0.02–0.08, so the effects are scaled by
        // the fraction of that envelope in use (see CORTISOL_PEAK_LEVEL).
        let cort_stress = cortisol_stress_fraction(cort);
        // Serotonin's stress buffer: elevated 5-HT tone (the 5-HT1A
        // defensive-system arm — Deakin, 1991; Graeff et al., 1996)
        // softens the cortisol valence drag. The excess is normalized
        // against the distance from serotonin's resting operating point
        // to saturating occupancy, so at or below resting serotonin the
        // drag is untouched and only genuinely elevated tone buffers.
        let srt_base =
            crate::neurochemical::spec::spec(crate::neurochemical::serotonin::INDEX).baseline;
        let srt_excess = ((srt - srt_base) / (1.0 - srt_base)).clamp(0.0, 1.0);

        self.valence = da * 0.25 + srt * 0.25 + oxy * 0.10 + end * 0.15 + ne * 0.10
            - cort_stress * 0.35 * (1.0 - SEROTONIN_STRESS_BUFFER * srt_excess)
            - glu_excess * 0.15
            + da_srt_synergy;
        self.valence = crate::state::sanitize::finite_or(self.valence, 0.0);

        // Global tone: mean of effective levels
        let sum: f32 = self.effective_levels.iter().sum();
        self.global_tone = crate::state::sanitize::finite_or(sum / NEUROCHEMICAL_COUNT as f32, 0.0);

        // Plasticity gate: BDNF amplitude × the corticosteroid LTP
        // inverted-U (Diamond et al., 1992; MR/GR ratio model, de Kloet
        // et al., 1999) — optimal at intermediate cortisol, degraded
        // toward both adrenalectomy-low and GR-saturated levels.
        let bdnf = eff(crate::neurochemical::bdnf::INDEX);
        self.plasticity_gate =
            crate::state::sanitize::finite_or(bdnf * corticosteroid_ltp_facilitation(cort), 0.0);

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
    ///
    /// `network` is the sleep-wake populations' current levels — the
    /// recompute after the boost must read arousal off the body's own
    /// switch, not the chemistry-only fallback.
    pub fn wake_recovery(&mut self, network: NetworkLevels) {
        let cort = self.chemicals[crate::neurochemical::cortisol::INDEX].level;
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
        for (i, chem) in self.chemicals.iter_mut().enumerate() {
            // Skip stress hormones — they have no baseline and should
            // stay at zero when there is no stressor.
            if matches!(
                i,
                crate::neurochemical::cortisol::INDEX | crate::neurochemical::crh::INDEX
            ) {
                continue;
            }
            let baseline = chem.baseline;
            let level = chem.level;
            let genetic = crate::neurochemical::spec::spec(i).baseline;
            // Boost depleted levels toward baseline.
            if level < baseline {
                let gap = baseline - level;
                chem.level = level + gap * 0.5;
                chem.velocity = 0.0;
            } else if level < genetic * 0.9 {
                // Baseline has drifted down with the level. Boost
                // toward the genetic baseline instead.
                let gap = genetic - level;
                chem.level = level + gap * 0.5;
                chem.baseline = genetic;
                chem.velocity = 0.0;
            }
            // Resensitize receptors toward their default state. A
            // daemon restart is analogous to waking up — after sleep,
            // the brain rapidly restores receptor sensitivity and
            // reverses desensitization/internalization that built up
            // from sustained high levels in the previous session.
            // Move each adaptation factor 50% of the way back to 1.0.
            let sensitivity = chem.receptor_sensitivity;
            if sensitivity < 0.9 {
                chem.receptor_sensitivity = sensitivity + (1.0 - sensitivity) * 0.5;
            }
            let desens = chem.desensitization_factor;
            if desens < 0.9 {
                chem.desensitization_factor = desens + (1.0 - desens) * 0.5;
            }
            let intern = chem.internalization_factor;
            if intern < 0.9 {
                chem.internalization_factor = intern + (1.0 - intern) * 0.5;
            }
        }
        // Recompute derived fields (effective levels, arousal, valence,
        // plasticity_gate, phase) from the boosted levels and
        // resensitized receptors, on the body's own arousal readout.
        self.recompute_derived_with_network(network);
    }

    /// Recompute all derived fields using the default tick time scale.
    pub fn recompute_derived(&mut self) {
        self.recompute_derived_with_dt(1.0, None);
    }

    /// Recompute all derived fields the way a live body must read them:
    /// cortical arousal follows the sleep-wake network's populations
    /// (LC for waking activation, REM-on for REM), not the Wilson-Cowan
    /// fallback. Callers that recompute after an out-of-tick impulse
    /// (inference feedback, dyadic impulses) must pass the network
    /// through here — the plain `recompute_derived` would drag the
    /// arousal readout off the body's own switch every call.
    pub fn recompute_derived_with_network(&mut self, network: NetworkLevels) {
        self.recompute_derived_with_dt(1.0, Some(network));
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
        let eff = |id: usize| -> f32 { self.effective_levels[id] };
        let raw = |id: usize| -> f32 { self.chemicals[id].level };

        let adn_eff = eff(crate::neurochemical::adenosine::INDEX);
        let adn_raw = raw(crate::neurochemical::adenosine::INDEX);
        let hist = eff(crate::neurochemical::histamine::INDEX);
        let cort = eff(crate::neurochemical::cortisol::INDEX);
        let ne = eff(crate::neurochemical::norepinephrine::INDEX);
        let srt = eff(crate::neurochemical::serotonin::INDEX);
        let da = eff(crate::neurochemical::dopamine::INDEX);
        let ach = eff(crate::neurochemical::acetylcholine::INDEX);
        let gaba = eff(crate::neurochemical::gaba::INDEX);
        let mel = eff(crate::neurochemical::melatonin::INDEX);
        let ox = eff(crate::neurochemical::orexin::INDEX);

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
        // The adenosine conjunct names the usual descent — pressure
        // high, arousal falling through its gate. The N1 path names
        // the state the conjunct can't see: arousal already in the
        // deep-descent band on its own. The wake systems' readout
        // *is* the drowsiness at that depth — asking adenosine to
        // corroborate it is what let the phase claim Active while
        // the body's own axis said otherwise.
        let n1_arousal = if current == MentalPhase::Drowsy {
            N1_AROUSAL_STAY
        } else {
            N1_AROUSAL_GATE
        };
        if (adn > drowsy_adn && self.arousal < drowsy_arousal) || self.arousal < n1_arousal {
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
            let id = chem.id as usize;
            let default_baseline = crate::neurochemical::spec::spec(id).baseline;
            // Level: reset to baseline (the homeostatic set-point)
            if !chem.level.is_finite() {
                chem.level = default_baseline;
            }
            // Velocity: reset to zero (no momentum)
            if !chem.velocity.is_finite() {
                chem.velocity = 0.0;
            }
            // Baseline: reset to genetic default
            if !chem.baseline.is_finite() {
                chem.baseline = default_baseline;
            }
            // Tonic level: reset to baseline
            if !chem.tonic_level.is_finite() {
                chem.tonic_level = default_baseline;
            }
            // Phasic level: reset to zero (no burst)
            if !chem.phasic_level.is_finite() {
                chem.phasic_level = 0.0;
            }
            // Receptor sensitivity: reset to 1.0 (no adaptation)
            if !chem.receptor_sensitivity.is_finite() {
                chem.receptor_sensitivity = 1.0;
            }
            // Receptor subtypes: reset to defaults
            if !chem.receptor_subtypes[0].is_finite() || !chem.receptor_subtypes[1].is_finite() {
                chem.receptor_subtypes = crate::neurochemical::spec::spec(id).receptor_subtypes;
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
        if !self.acth_level.is_finite() {
            self.acth_level = 0.0;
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
        // The reserved tail is dead space — keep it zero so whatever
        // it once held (a removed precursor economy, or stale bytes
        // from an older state file) can never be mistaken for state.
        self._reserved_v6 = [0; 164];

        let homeostatic_rate = params.homeostatic_rate;
        // Damping is a velocity *retention* factor applied as
        // `damping.powf(dt_scale)`. Non-finite input falls back to the
        // stable default; finite values carry through unmodified.
        let damping = crate::state::sanitize::finite_or(params.damping, 0.85);
        let adaptation_rate = params.adaptation_rate;
        let baseline_adaptation_rate = params.baseline_adaptation_rate;
        // Non-finite dt falls back to the canonical step; finite values
        // carry through so callers can exercise the model's full
        // temporal response.
        let dt = crate::state::sanitize::finite_or(params.dt, DT);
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
        let mel_idx = crate::neurochemical::melatonin::INDEX;
        let light_suppression = if params.light_lux > 0.0 {
            1.0 / (1.0 + (params.light_lux / MELATONIN_LIGHT_EC50_LUX).powf(MELATONIN_LIGHT_HILL))
        } else {
            // No eye, or darkness: nothing suppresses synthesis.
            1.0
        };
        let mel_ss =
            (MELATONIN_SECRETION_RATE * mel_factor * light_suppression) / MELATONIN_METABOLIC_RATE;
        // Exact decay e^{−k·dt} in f64: k·dt is ~1e-4 at the 200 ms
        // heartbeat, where f32 exp loses precision.
        let mel_decay = (-f64::from(MELATONIN_METABOLIC_RATE) * f64::from(dt)).exp() as f32;
        let mel_level = self.chemicals[mel_idx].level;
        self.chemicals[mel_idx].level = crate::state::sanitize::finite_clamp(
            mel_ss + (mel_level - mel_ss) * mel_decay,
            0.0,
            1.0,
        );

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
        let mut circadian_baselines = [0.0f32; NEUROCHEMICAL_COUNT];
        for (i, cb) in circadian_baselines
            .iter_mut()
            .enumerate()
            .take(NEUROCHEMICAL_COUNT)
        {
            let id = self.chemicals[i].id as usize;
            let modifier = self.circadian_baseline_modifier(id);
            // Apply circadian modulation on top of the adapted baseline
            // (not the genetic default), so that sleep pressure accumulation
            // and emotional adaptation are preserved.
            *cb = crate::state::sanitize::finite_clamp(
                self.chemicals[i].baseline * modifier,
                0.05,
                0.95,
            );
        }

        // Basal forebrain: when the sleep-wake network is not driving
        // ACh, the region's cholinergic set-point is the homeostatic
        // baseline shaped by its own two modulators — A1 occupancy on
        // the wake-active population (the somnogenic signal acting at
        // its site) and the expected-uncertainty drive. When the
        // network IS driving, this entry is never read: ACh relaxes
        // toward `basal_forebrain::release_target` below instead.
        let ach_idx = crate::neurochemical::acetylcholine::INDEX;
        circadian_baselines[ach_idx] = basal_forebrain::wake_setpoint(
            circadian_baselines[ach_idx],
            self.chemicals[crate::neurochemical::adenosine::INDEX].level,
            params.expected_uncertainty,
        );

        // Recompute derived fields so the coupling snapshot reflects the
        // *current* chemical state, not the previous tick's cache. Between
        // ticks, apply_impulse / apply_impulse (from IPC, active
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
            self.chemicals[crate::neurochemical::dopamine::INDEX].subtype_effective_level();

        // Region-specific SRT→DA coupling: override the matrix value
        // based on the active brain region. The matrix's SRT→DA entry
        // is inert — this coupling is always overridden by the
        // region-specific path below (Default = -0.025, the average
        // of the striatum and PFC paths), modeling 5-HT2A (striatum,
        // inhibitory) and 5-HT1A (PFC, facilitatory) receptor subtypes.
        let region = self.active_region();
        let srt_da_override = region.srt_to_da_coupling();
        let da_idx = crate::neurochemical::dopamine::INDEX;
        let srt_idx = crate::neurochemical::serotonin::INDEX;
        let glu_idx = crate::neurochemical::glutamate::INDEX;
        let gaba_idx = crate::neurochemical::gaba::INDEX;
        let crh_idx = crate::neurochemical::crh::INDEX;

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
            let is_melatonin = i == crate::neurochemical::melatonin::INDEX;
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
                i == crate::neurochemical::cortisol::INDEX || i == crate::neurochemical::crh::INDEX;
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
            // And with the homeostatic force disabled there is no
            // restoring force at all — any persistent positive coupling
            // input integrates into the level unboundedly during wake
            // (velocity is never pulled back), so a small tonic push
            // random-walks adenosine to the 1.0 clamp over ~an hour of
            // wake and the A1 mechanism then sags basal-forebrain ACh
            // even with accumulation pinned off. The dedicated
            // mechanism owns the level in every state, so skip the
            // generic update unconditionally; coupling inputs to
            // adenosine are retired with it (arousal-scaled Process S
            // already carries the activity→adenosine drive).
            let is_adenosine = i == crate::neurochemical::adenosine::INDEX;
            let is_glutamate = i == crate::neurochemical::glutamate::INDEX;
            if is_adenosine {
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
                    crate::neurochemical::acetylcholine::INDEX,
                    crate::neurochemical::serotonin::INDEX,
                    crate::neurochemical::norepinephrine::INDEX,
                    crate::neurochemical::gaba::INDEX,
                    crate::neurochemical::histamine::INDEX,
                    crate::neurochemical::orexin::INDEX,
                ]
                .contains(&i);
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
            } else if hormone_clearance.is_some() {
                // Circulating hormones bypass the generic update
                // below; their restoring channel is the measured
                // first-order clearance, applied directly to level.
                // (Value unused — the branch `continue`s before the
                // velocity update — but kept explicit so a reorder
                // cannot silently reactivate the neural spring.)
                0.0
            } else {
                let deviation = homeostatic_baseline - self.chemicals[i].level;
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
            let self_baseline = self.chemicals[i].baseline;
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
                let j_baseline = self.chemicals[j].baseline;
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

            // Stochastic fluctuation (diffusion forcing on the spring —
            // the mean-reverting part of the Ornstein-Uhlenbeck-like
            // behavior is supplied by the homeostatic restoring force).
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
            //
            // The kick scales with √dt, not dt: for a stochastic
            // forcing term the increment variance must be proportional
            // to the step (Euler–Maruyama), so the injected diffusion is
            // time-step invariant. A linear-dt term makes noise power
            // shrink quadratically under sub-stepping — the fluctuation
            // amplitude then depends on the caller's cadence, which is
            // the same class of defect the exponential decays here are
            // written to avoid.
            let noise = if params.noise_amplitude > 0.0 && params.noise_seed > 0 {
                let hash = neuro_noise_hash(params.noise_seed, i as u64);
                let r01 = (hash as f32) / (u32::MAX as f32); // [0, 1)
                let r11 = r01 * 2.0 - 1.0; // [-1, 1)
                let deviation = (self.chemicals[i].level - homeostatic_baseline).abs();
                let proximity = (1.0 - deviation * 2.0).max(0.0); // 1 near baseline, 0 far
                params.noise_amplitude * r11 * proximity * dt.sqrt()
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
                let drive = if i == crate::neurochemical::endorphin::INDEX {
                    // β-endorphin is co-released equimolarly with ACTH
                    // from POMC in the anterior pituitary (Guillemin
                    // et al., Science 1977; Allen & Herbert, PNAS
                    // 1978) — the pituitary's ACTH level is the drive,
                    // so SHRP gating propagates for free.
                    ENDORPHIN_POMC_DRIVE * self.acth_level
                } else if i == crate::neurochemical::vasopressin::INDEX {
                    // Parvocellular PVN neurons co-secrete AVP with CRH
                    // into the hypophyseal portal blood during stress
                    // (Endotext; Antoni 1993).
                    VASOPRESSIN_CRH_DRIVE * eff_snapshot[crh_idx]
                } else {
                    0.0
                };
                // Exact first-order evolution over the step:
                //   dx/dt = k·(B − x) + d
                // with k = metabolic_rate, B = homeostatic_baseline,
                // d = drive held constant — the closed form is
                //   x(dt) = B + d/k + (x0 − B − d/k)·e^(−k·dt).
                // The `rate·(B−x)·dt` Euler form it replaces lagged
                // its own relaxation rate at heartbeat-sized dt;
                // chemicals don't tick, they decay.
                let k = metabolic_rate;
                let eq = if k > 1e-12 {
                    homeostatic_baseline + drive / k
                } else {
                    homeostatic_baseline
                };
                let e = (-k * dt).exp();
                // The noise is a level diffusion kick (√dt-scaled), not
                // another rate term — adding it inside the rate would
                // shrink it to dt^1.5 and make it invisible.
                self.chemicals[i].level = eq + (self.chemicals[i].level - eq) * e + noise;
                let coupled = coupling_force * HORMONE_COUPLING_GAIN;
                if coupled < 0.0 {
                    // Suppression of a circulating pool acts as enhanced
                    // clearance — inhibited secretion cannot pull hormone
                    // out of the blood faster than proportionally. A
                    // linear drain pinned cortisol at literal zero
                    // whenever GABA/SRT/OXY tone exceeded its basal
                    // secretion: a level of exactly none is Addisonian,
                    // not suppressed.
                    self.chemicals[i].level *= (coupled * dt).exp();
                } else {
                    self.chemicals[i].level += coupled * dt;
                }
                self.chemicals[i].level =
                    crate::state::sanitize::finite_clamp(self.chemicals[i].level, 0.0, 1.0);
                self.chemicals[i].velocity = 0.0;
                continue;
            }

            // Exact damped integrator for the (level, velocity) pair:
            //   dv/dt = F − γv,   dx/dt = v
            // with F = homeostatic + coupling force held constant over
            // the step, and γ the continuous damping rate implied by
            // the per-step retention `damping.powf(dt_scale)` —
            // i.e. γ = −ln(damping)/DT per second. The closed form
            //   v1 = v0·e^(−γdt) + (F/γ)(1−e^(−γdt))
            //   x1 = x0 + v0·(1−e^(−γdt))/γ + (F/γ)(dt − (1−e^(−γdt))/γ)
            // is the continuous solution, not an Euler approximation:
            // unconditionally stable at any dt, and identical to the
            // old kick-damp-drift in the small-step limit. The noise
            // kick lands on velocity first, as an impulse, and then
            // decays with the same e^(−γdt) as everything else.
            let f = homeostatic_force + coupling_force;
            let v0 = self.chemicals[i].velocity + noise;
            let gamma = -(damping.ln()) / DT;
            let (v1, x1) = if !gamma.is_finite() || gamma.abs() < 1e-4 {
                // Undamped / numerically singular limit:
                // v1 = v0 + F·dt,  x1 = x0 + v0·dt + ½F·dt².
                (
                    v0 + f * dt,
                    self.chemicals[i].level + v0 * dt + 0.5 * f * dt * dt,
                )
            } else {
                let e = (-gamma * dt).exp();
                let a = (1.0 - e) / gamma;
                (
                    v0 * e + f * a,
                    self.chemicals[i].level + v0 * a + (f / gamma) * (dt - a),
                )
            };
            self.chemicals[i].velocity = v1;
            self.chemicals[i].level = x1;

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
            if i == crate::neurochemical::acetylcholine::INDEX {
                let ach_excess = (self.chemicals[i].level - homeostatic_baseline).max(0.0);
                let decay_factor = (1.0_f32 - ACH_DEGRADATION_RATE).powf(dt_scale);
                self.chemicals[i].level -= ach_excess * (1.0 - decay_factor);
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
                let glu_excess = (self.chemicals[i].level - homeostatic_baseline).max(0.0);
                let uptake_factor = (1.0_f32 - GLUTAMATE_EAAT_RATE).powf(dt_scale);
                self.chemicals[i].level -= glu_excess * (1.0 - uptake_factor);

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
                    (eff_snapshot[gaba_idx] - self.chemicals[gaba_idx].baseline).max(0.0);
                self.chemicals[i].level -= GLUTAMATE_GAD_RATE * gaba_excess * dt;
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
            // CRH is a hypothalamic releasing hormone; it keeps a fast
            // metabolic leak here (1.9e-3/s ≈ 6 min, the measured fast
            // plasma component — see the constant's doc) so a stress
            // signal does not persist after its cause is gone. Applied
            // directly to level (not through velocity) as
            // `exp(-rate * dt)` for time-invariance and stability at
            // large dt values.
            if is_stress_hormone {
                self.chemicals[i].level *= (-CRH_METABOLIC_RATE * dt).exp();
            }

            // Endocannabinoid activity-dependent synthesis: postsynaptic
            // neurons produce eCB when strongly activated by glutamate
            // (excitation) or GABA (inhibition). This is the canonical
            // trigger for retrograde endocannabinoid signaling (Kano et
            // al., 2009), providing a fast, local negative feedback that
            // dampens both excitatory and inhibitory input.
            if i == crate::neurochemical::endocannabinoid::INDEX {
                let activity = eff_snapshot[glu_idx] + eff_snapshot[gaba_idx];
                let synthesis = activity * params.ecb_activity_coupling * dt;
                self.chemicals[i].level += synthesis;
            }

            self.chemicals[i].level =
                crate::state::sanitize::finite_clamp(self.chemicals[i].level, 0.0, 1.0);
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
        let gaba_eff = self.effective(crate::neurochemical::gaba::INDEX);
        let ach_eff = self.effective(crate::neurochemical::acetylcholine::INDEX);
        if gaba_eff > 0.8 && ach_eff > 0.6 {
            let disinhibition_force = (gaba_eff - 0.8) * (ach_eff - 0.6) * 0.5;
            self.chemicals[crate::neurochemical::glutamate::INDEX].level +=
                disinhibition_force * dt;
            self.chemicals[crate::neurochemical::glutamate::INDEX].level =
                crate::state::sanitize::finite_clamp(
                    self.chemicals[crate::neurochemical::glutamate::INDEX].level,
                    0.0,
                    1.0,
                );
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
        let adn_idx = crate::neurochemical::adenosine::INDEX;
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
            // model hours, adenosine was below 0.65 in 0.0% of NREM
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
            let lower_asymptote = f64::from(ADENOSINE_LOWER_ASYMPTOTE); // resting level; the baseline never moves
            let current_level = f64::from(self.chemicals[adn_idx].level);
            let new_level =
                lower_asymptote + (-dt_hours / chi_s).exp() * (current_level - lower_asymptote);
            self.chemicals[adn_idx].level =
                crate::state::sanitize::finite_clamp(new_level as f32, 0.0, 1.0);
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
            // Metabolic load scales the production rate, not the level:
            // adenosine is a retaliatory metabolite of the ATP
            // synthesis/utilization imbalance (Latini & Pedata 2001), so
            // sustained ATP deficit / supra-rest pump workload raises r'.
            // Full-scale load (1.0) at most doubles accumulation — a
            // metabolic crisis can shorten sleep latency but cannot
            // override the homeostat or bypass the upper asymptote.
            let metabolic_factor = 1.0 + f64::from(params.adenosine_metabolic_load.max(0.0));
            let r_prime = f64::from(params.adenosine_accumulation_rate)
                * activity_factor
                * drowsy_factor
                * metabolic_factor;
            let upper_asymptote = f64::from(ADENOSINE_UPPER_ASYMPTOTE); // leave headroom below 1.0
            let current_level = f64::from(self.chemicals[adn_idx].level);
            let new_level =
                upper_asymptote - (-r_prime * dt_hours).exp() * (upper_asymptote - current_level);
            self.chemicals[adn_idx].level =
                crate::state::sanitize::finite_clamp(new_level as f32, 0.0, 1.0);
        }
        self.chemicals[adn_idx].level =
            crate::state::sanitize::finite_clamp(self.chemicals[adn_idx].level, 0.0, 1.0);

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
                let target = f64::from(target);
                let cur = f64::from(chem.level);
                chem.level = crate::state::sanitize::finite_clamp(
                    (target - (-rate).exp() * (target - cur)) as f32,
                    0.0,
                    1.0,
                );
            };
            let (lc, vlpo, rem) = (net.lc, net.vlpo, net.rem);
            let adn_raw = self.chemicals[adn_idx].level;
            relax(
                &mut self.chemicals[crate::neurochemical::acetylcholine::INDEX],
                basal_forebrain::release_target(lc, rem, adn_raw, params.expected_uncertainty),
            );
            relax(
                &mut self.chemicals[crate::neurochemical::serotonin::INDEX],
                (SRT_BASE + SRT_FROM_LC * lc - SRT_FROM_REM * rem).clamp(0.0, 1.0),
            );
            relax(
                &mut self.chemicals[crate::neurochemical::norepinephrine::INDEX],
                (NE_FROM_LC * lc - NE_FROM_REM * rem).clamp(0.0, 1.0),
            );
            relax(
                &mut self.chemicals[crate::neurochemical::gaba::INDEX],
                GABA_BASE + GABA_FROM_VLPO * vlpo * (1.0 - rem) - GABA_FROM_REM * rem,
            );
            let wake_excess = ((lc - LC_SLEEP_FLOOR) / (LC_WAKE - LC_SLEEP_FLOOR)).clamp(0.0, 1.0);
            relax(
                &mut self.chemicals[crate::neurochemical::histamine::INDEX],
                HIST_FROM_LC * wake_excess,
            );
            relax(
                &mut self.chemicals[crate::neurochemical::orexin::INDEX],
                OX_FROM_LC * wake_excess,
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
        let cort_level = self.chemicals[crate::neurochemical::cortisol::INDEX].level;
        let srt_level = self.chemicals[crate::neurochemical::serotonin::INDEX].level;
        let bdnf_baseline = self.chemicals[crate::neurochemical::bdnf::INDEX].baseline;
        let bdnf_level = self.chemicals[crate::neurochemical::bdnf::INDEX].level;
        if cort_level < STRESS_CORTISOL_GATE && bdnf_level < bdnf_baseline {
            let recovery = srt_level * params.bdnf_recovery_rate * dt_scale;
            self.chemicals[crate::neurochemical::bdnf::INDEX].level += recovery;
            self.chemicals[crate::neurochemical::bdnf::INDEX].level =
                crate::state::sanitize::finite_clamp(
                    self.chemicals[crate::neurochemical::bdnf::INDEX].level,
                    0.0,
                    1.0,
                );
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
        let crh_eff = self.effective_levels[crate::neurochemical::crh::INDEX];
        let cort_eff = self.effective_levels[crate::neurochemical::cortisol::INDEX];

        // Step 1: CRH drives ACTH production (delayed approach)
        // ACTH approaches a target set by CRH effective level, scaled
        // by maturation. When immature, ACTH can't rise even if CRH
        // is elevated — the pituitary is unresponsive.
        // Use exponential approach for time-invariance at
        // ACTH_APPROACH_RATE (0.017/s → time constant ~60 s, the
        // measured pituitary onset scale). The previous `* 0.02 *
        // dt_scale` was a per-tick rate scaled by dt_scale, which is
        // only correct at the reference tick rate.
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
        let vp_dev = (self.effective_levels[crate::neurochemical::vasopressin::INDEX]
            - self.chemicals[crate::neurochemical::vasopressin::INDEX].baseline)
            .max(0.0);
        let oxy_dev = (self.effective_levels[crate::neurochemical::oxytocin::INDEX]
            - self.chemicals[crate::neurochemical::oxytocin::INDEX].baseline)
            .max(0.0);
        let pituitary_gain = (1.0 + VASOPRESSIN_ACTH_POTENTIATION * vp_dev
            - OXYTOCIN_HPA_ATTENUATION * oxy_dev)
            .clamp(0.5, 1.8);
        // Basal drive: the SCN's tonic circadian secretion — the HPA
        // axis is never silent in a living body. Scaled by maturation
        // (SHRP blunts the whole axis) and the pituitary gain, exactly
        // like the CRH drive it sits beside.
        let acth_target = (crh_eff * CRH_TO_ACTH_GAIN
            + HPA_BASAL_DRIVE * self.hpa_circadian_factor())
            * maturation
            * pituitary_gain;
        // Exponential approach for time-invariance at the measured
        // pituitary onset scale (ACTH_APPROACH_RATE, τ ≈ 60 s — ACTH is
        // measurable ~1–5 min after a stressor; Dickerson & Kemeny 2004).
        // The previous 0.2 s⁻¹ rate gave τ ≈ 5 s, compressing the real
        // pituitary lag to a handful of integration steps.
        let acth_alpha = 1.0 - (-ACTH_APPROACH_RATE * dt).exp();
        self.acth_level += (acth_target - self.acth_level) * acth_alpha;
        self.acth_level = crate::state::sanitize::finite_clamp(self.acth_level, 0.0, 1.0);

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
        let cort_idx = crate::neurochemical::cortisol::INDEX;
        let acth_drive_per_tick = self.acth_level * 0.001 * maturation;
        self.chemicals[cort_idx].level += acth_drive_per_tick * dt_scale;

        // Compute cortisol excess once for the negative feedback
        // steps and clearance below.
        let cort_baseline = self.chemicals[cort_idx].baseline;
        let cort_excess = (self.chemicals[cort_idx].level - cort_baseline).max(0.0);

        // Step 3: Cortisol negative feedback to ACTH
        // High cortisol suppresses ACTH (long-loop negative feedback) —
        // the primary brake on runaway cortisol. The drain is written
        // against ACTH_APPROACH_RATE so the feedback/feed-forward
        // balance (acth* = target − gain·cort_eff) is invariant to the
        // pituitary's speed: as an absolute per-tick rate it became
        // ~12× stronger than the approach once the approach was slowed
        // to the measured onset scale.
        self.acth_level -= cort_eff * HPA_CORTISOL_FEEDBACK_GAIN * ACTH_APPROACH_RATE * dt;
        self.acth_level = crate::state::sanitize::finite_clamp(self.acth_level, 0.0, 1.0);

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
        self.chemicals[cort_idx].level *= (-clearance_exponent).exp();
        self.chemicals[cort_idx].level =
            crate::state::sanitize::finite_clamp(self.chemicals[cort_idx].level, 0.0, 1.0);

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
            // Phasic decay: exponential at the measured extrasynaptic
            // timescale (PHASIC_DECAY_TAU_SECS = 1.5 s — FSCV phasic
            // transients decay with τ ≈ 1.4–1.7 s; Courtney & Ford
            // 2014). Halves in ~1 s, reaching near-zero in ~5 s.
            chem.phasic_level *= (-dt / PHASIC_DECAY_TAU_SECS).exp();
            let is_dopamine = chem.id as usize == crate::neurochemical::dopamine::INDEX;
            chem.phasic_level = if is_dopamine {
                crate::state::sanitize::finite_or(chem.phasic_level, 0.0)
            } else {
                crate::state::sanitize::finite_clamp(chem.phasic_level, 0.0, 1.0)
            };

            // Tonic approach: slowly tracks the current level.
            // Rate 0.002/step at 10 Hz = 0.02/sec → time constant ~50
            // seconds. This is the slow background level that changes
            // over minutes, distinct from the fast phasic bursts.
            // Use f64 arithmetic for the slow tonic accumulator.
            let new_tonic = f64::from(chem.tonic_level)
                + (f64::from(chem.level) - f64::from(chem.tonic_level))
                    * 0.002_f64
                    * f64::from(dt_scale);
            chem.tonic_level = if is_dopamine {
                crate::state::sanitize::finite_or(new_tonic as f32, chem.level)
            } else {
                crate::state::sanitize::finite_clamp(new_tonic as f32, 0.0, 1.0)
            };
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
            // Reuptake: proportional to current level (recycling)
            chem.vesicular_pool += chem.level * 0.0005 * dt_scale;
            chem.vesicular_pool =
                crate::state::sanitize::finite_clamp(chem.vesicular_pool, 0.0, 1.0);
        }

        // Hard clamps on cortisol and NE to prevent runaway stress/arousal.
        // These are safety mechanisms in case the emotional regulator fails
        // or coupling forces push beyond safe limits.
        // Use finite_clamp for NaN safety: native clamp passes NaN through.
        self.chemicals[crate::neurochemical::cortisol::INDEX].level =
            crate::state::sanitize::finite_clamp(
                self.chemicals[crate::neurochemical::cortisol::INDEX].level,
                0.0,
                params.cortisol_max,
            );
        self.chemicals[crate::neurochemical::norepinephrine::INDEX].level =
            crate::state::sanitize::finite_clamp(
                self.chemicals[crate::neurochemical::norepinephrine::INDEX].level,
                0.0,
                params.ne_max,
            );

        // Receptor adaptation: split into three mechanisms ordered by
        // the biological cascade — the response to sustained agonist is
        //
        //   desensitization (seconds–minutes)
        //     → internalization (minutes–hours)
        //       → density downregulation (hours–days)
        //
        // 1. Desensitization (fastest, phosphorylation-based, reversible
        //    in minutes): responds first to high levels. β2AR loses ~80%
        //    of adenylyl-cyclase coupling within ~30 min of full agonist
        //    and phosphorylates 11–13× within 1 min (January et al.,
        //    JBC 1997). The desensitization_factor decreases when
        //    level > baseline and recovers when level ≤ baseline.
        //
        // 2. Internalization (intermediate, membrane removal, reversible
        //    in tens of minutes to hours): endocytosis follows
        //    phosphorylation — ~55% of β2AR is internalized at 30 min.
        //
        // 3. receptor_sensitivity (slowest, receptor density/expression,
        //    days): the original mechanism. Chronic exposure changes
        //    receptor number long after functional desensitization has
        //    run. Asymmetric rates: downregulation is ~3x faster than
        //    upregulation (supersensitivity develops slowly).
        //
        // 4. Sleep receptor resensitization: during sleep, all three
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
            let chem_id = chem.id as usize;
            let chem_adapt_rate =
                adaptation_rate * crate::neurochemical::spec::spec(chem_id).adaptation_multiplier;

            let deviation = chem.level - chem.baseline;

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
            // Each factor's passive recovery (turnover) is ordered the
            // same way as its adaptation rate, matching the biological
            // recovery cascade: dephosphorylation/resensitization is fast
            // (desens 5× → τ ~3 min), membrane recycling intermediate
            // (intern 1× → τ ~17 min), receptor synthesis/replacement
            // slowest (sens 0.2× → τ ~80 min, the compressed days-scale
            // term). Because downregulation is health-scaled, it weakens
            // as receptors burn out, and turnover then restores function:
            // - In normal overstimulation: desensitization carries the
            //   acute adaptation and recovers quickly once the drive
            //   drops — matching measured β2AR resensitization.
            // - In extreme burnout: effective deviation → 0, downregulation
            //   stalls, and turnover pulls every factor back toward 1.0.
            //   Under sustained strong drive the factors correctly stay
            //   downregulated — chronic agonist produces chronic tolerance.
            let sens_turnover = RECEPTOR_TURNOVER_RATE * 0.2 * dt_scale;
            let desens_turnover = RECEPTOR_TURNOVER_RATE * 5.0 * dt_scale;
            let intern_turnover = RECEPTOR_TURNOVER_RATE * dt_scale;

            // Receptor sensitivity adaptation — the slowest of the three
            // mechanisms: receptor density/expression changes over hours
            // to days, long after functional desensitization has run.
            {
                let rate = if deviation > 0.0 {
                    chem_adapt_rate * 0.2 // downregulation: slowest
                } else {
                    chem_adapt_rate * 0.06 // upregulation: ~3x slower still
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
            // Receptor turnover (background recovery — synthesis is the
            // slowest replacement pathway)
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

            // Desensitization (fastest, minutes): responds first to current
            // deviation — phosphorylation/arrestin uncoupling is the
            // earliest adaptation mechanism (β2AR phosphorylation rises
            // 11–13× within 1 min of agonist exposure; January et al.,
            // JBC 1997). Use effective deviation for downregulation.
            let desens_rate = chem_adapt_rate * 5.0;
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
            // Receptor turnover (background recovery — dephosphorylation/
            // resensitization is the fastest replacement pathway)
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

            // Internalization (intermediate, tens of minutes–hours):
            // endocytosis follows desensitization but precedes density
            // change — ~55% of β2AR is internalized within 30 min of
            // agonist exposure (January et al., JBC 1997; DAMGO/MOR
            // 50–58%). Use effective deviation for downregulation.
            let intern_rate = chem_adapt_rate;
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
            // Receptor turnover (background recovery — membrane recycling
            // is intermediate)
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
            // Melatonin is the same kind of exception: its level is
            // owned by the circadian oscillator, so a baseline that
            // drifts toward the oscillating level would only corrupt
            // the deviation signal coupling reads.
            let chem_id = chem.id as usize;
            if chem_id == crate::neurochemical::adenosine::INDEX
                || chem_id == crate::neurochemical::cortisol::INDEX
                || chem_id == crate::neurochemical::crh::INDEX
                || chem_id == crate::neurochemical::melatonin::INDEX
            {
                continue;
            }
            let deviation = chem.level - chem.baseline;
            let genetic_baseline = crate::neurochemical::spec::spec(chem_id).baseline;
            let base_rate = baseline_adaptation_rate * dt_scale;
            // Restoring force toward the genetic baseline. The rate is
            // now 10x slower than the original, preventing the
            // self-reinforcing trap where high levels push baselines up,
            // weakening the homeostatic restoring force. The slower
            // rate gives the homeostatic force time to pull levels
            // toward genetic baselines before the baselines can adapt.
            let restoring = (genetic_baseline - chem.baseline) * base_rate;
            chem.baseline += deviation * base_rate + restoring;
            chem.baseline = crate::state::sanitize::finite_clamp(chem.baseline, 0.05, 0.95);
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
            let cort_idx = crate::neurochemical::cortisol::INDEX;
            let da_idx_m = crate::neurochemical::dopamine::INDEX;
            let srt_idx_m = crate::neurochemical::serotonin::INDEX;

            let cort_tonic = self.chemicals[cort_idx].tonic_level;
            let cort_base = self.chemicals[cort_idx].baseline;
            let da_tonic = self.chemicals[da_idx_m].tonic_level;
            let da_base = self.chemicals[da_idx_m].baseline;
            let srt_tonic = self.chemicals[srt_idx_m].tonic_level;
            let srt_base = self.chemicals[srt_idx_m].baseline;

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
    /// This is a convenience wrapper around [`NeurochemicalVector::tick_with_params`] that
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
/// Acetylcholine's map is the basal forebrain's own output equation —
/// `state::basal_forebrain::release_target` composes it with the region's
/// A1/uncertainty modulators and holds the coefficients.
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
/// 2005). Both follow LC *excess over the sleep floor*: the network's
/// sleep-stage LC means sit at ~0.13–0.15 while waking LC is ~0.96, so a
/// bare LC proportion leaves them at ~0.05 in sleep — reduced, not silent.
/// Anchored to their waking baselines of 0.30 at the waking LC level of
/// 0.963 (see tests/network_calibration.rs).
pub const LC_SLEEP_FLOOR: f32 = 0.15;
pub const LC_WAKE: f32 = 0.963;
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
    /// [`NeuroTickParams::adenosine_activity_coupling`]) so sleep pressure builds faster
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
    /// multiplies the base [`NeuroTickParams::adenosine_accumulation_rate`] by
    /// `(1.0 + adenosine_activity_coupling * arousal)` during wakefulness.
    /// A value of 0.0 disables the activity dependence; 0.5 means sleep
    /// pressure builds at 1.0–1.5× the base rate depending on arousal.
    ///
    /// This captures the well-established finding that sustained
    /// cognitive or physical effort shortens sleep latency by increasing
    /// adenosine (Porkka-Heiskanen et al., 2011).
    pub adenosine_activity_coupling: f32,
    /// Metabolic adenosine load in [0, 1] — the ion layer's measure of
    /// ATP deficit and supra-rest pump workload
    /// (`IonState::chemical_drive().adenosine_load`).
    ///
    /// Adenosine is a retaliatory metabolite of the ATP
    /// synthesis/utilization imbalance (Latini & Pedata 2001): metabolic
    /// load raises its *production rate*, so this scales the Process-S
    /// accumulation constant `r'` by `(1 + load)` — full-scale sustained
    /// metabolic crisis at most doubles sleep-pressure accumulation.
    /// It never writes the level directly: clearance stays glymphatic
    /// and Process-S owns the level on both arms of the cycle.
    /// 0.0 disables the coupling (chemistry in isolation).
    pub adenosine_metabolic_load: f32,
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
    /// The process is gated by plasticity_gate (BDNF × the MR/GR
    /// corticosteroid LTP inverted-U), so metaplasticity only occurs
    /// when the system is plastic.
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
    /// This parameter controls the amplitude of the stochastic forcing
    /// added to each chemical's velocity per tick (a level kick for the
    /// circulating hormone pools). The kick scales with √dt — the
    /// Euler–Maruyama diffusion convention — so the injected variance
    /// is per second, time-step invariant. The noise is seeded by
    /// `noise_seed` (which the daemon increments each tick) so it's
    /// deterministic given the same seed sequence.
    ///
    /// At 0.0: the system is deterministic (use for tests).
    /// At 0.0006: visible fluctuations around baseline, keeping all
    ///   chemicals gently oscillating — the same effective amplitude at
    ///   the 10 Hz reference step as the previous dt-scaled 0.002.
    ///   This matches the observed variability in tonic
    ///   neurotransmitter levels and prevents the system from settling
    ///   to a static fixed point.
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
    /// Expected uncertainty α in [0, 1] — the signal cortical
    /// acetylcholine reports (Yu & Dayan, Neuron 2005): the body's
    /// estimate of how unreliable its own predictions are. The daemon
    /// fills it from the inference engine's tracked precision via
    /// `state::basal_forebrain::expected_uncertainty`; the basal
    /// forebrain's release equation scales its wake component with it.
    /// At [`basal_forebrain::UNCERTAINTY_REFERENCE`] the drive is
    /// exactly neutral — the standalone default, since with no
    /// inference running there is no measured uncertainty to report.
    pub expected_uncertainty: f32,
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
        adenosine_metabolic_load: 0.0,      // set per sub-step from the ion layer
        ecb_activity_coupling: 0.01,        // activity-dependent eCB synthesis
        metaplasticity_rate: 0.000005,      // hours-timescale coupling adaptation
        maturation_level: 0.0,              // newborn — HPA dormant, set by daemon
        noise_amplitude: 0.0006,            // gentle stochastic fluctuations (√dt-scaled)
        noise_seed: 0,                      // daemon increments each tick
        receptor_resensitization_rate: 0.0, // set by daemon during sleep
        network_levels: None,               // set per sub-step from the sleep-wake network
        light_lux: 0.0,                     // set by daemon from the optic nerve each advance
        expected_uncertainty: basal_forebrain::UNCERTAINTY_REFERENCE, // neutral with no inference
    };

    /// Compressed-time parameters for testing and fast iteration.
    ///
    /// Same as [`NeuroTickParams::DEFAULT`] but with adenosine rates ~100x faster,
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
    assert!(offset_of!(Neurochemical, level) == 8);
    assert!(offset_of!(Neurochemical, baseline) == 12);
    assert!(offset_of!(Neurochemical, receptor_sensitivity) == 16);
    assert!(offset_of!(Neurochemical, velocity) == 20);
    assert!(offset_of!(Neurochemical, receptor_subtypes) == 24);
    assert!(offset_of!(Neurochemical, desensitization_factor) == 32);
    assert!(offset_of!(Neurochemical, internalization_factor) == 36);
    assert!(offset_of!(Neurochemical, tonic_level) == 40);
    assert!(offset_of!(Neurochemical, phasic_level) == 44);
    assert!(offset_of!(Neurochemical, vesicular_pool) == 48);
    assert!(offset_of!(Neurochemical, id) == 52);

    // CouplingMatrix (1296 bytes = 18×18×4)
    assert!(core::mem::size_of::<CouplingMatrix>() == 1296);

    // NeurochemicalVector (2584 bytes — the v6-appended 164-byte
    // reserved tail plus 4 bytes of tail padding for the vector's
    // 8-byte alignment)
    assert!(core::mem::size_of::<NeurochemicalVector>() == 2584);
    assert!(offset_of!(NeurochemicalVector, chemicals) == 0);
    assert!(offset_of!(NeurochemicalVector, coupling_matrix) == 1008);
    assert!(offset_of!(NeurochemicalVector, effective_levels) == 2304);
    assert!(offset_of!(NeurochemicalVector, global_tone) == 2376);
    assert!(offset_of!(NeurochemicalVector, arousal) == 2380);
    assert!(offset_of!(NeurochemicalVector, valence) == 2384);
    assert!(offset_of!(NeurochemicalVector, plasticity_gate) == 2388);
    assert!(offset_of!(NeurochemicalVector, gaba_a_allosteric) == 2392);
    assert!(offset_of!(NeurochemicalVector, bdnf_recovery_rate) == 2396);
    assert!(offset_of!(NeurochemicalVector, acth_level) == 2400);
    assert!(offset_of!(NeurochemicalVector, circadian_phase) == 2404);
    assert!(offset_of!(NeurochemicalVector, circadian_dt) == 2408);
    assert!(offset_of!(NeurochemicalVector, emergent_phase) == 2412);
    assert!(offset_of!(NeurochemicalVector, active_region) == 2413);
    assert!(offset_of!(NeurochemicalVector, _reserved_v6) == 2416);
    assert!(offset_of!(NeurochemicalVector, _pad_tail) == 2580);
};
