//! Dopamine — reward prediction error, motivation, salience.
//! Paired with `Self_World/Python/basal_ganglia/dopamine.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional receptor occupancy** of the effective
//! receptor pool — the quantity downstream effectors actually
//! transduce — computed from extrasynaptic concentration by the Hill
//! isotherm `occ = C^h / (EC50^h + C^h)`. This is deliberately NOT a
//! normalized 0–1 concentration fraction: occupancy is bounded by
//! pharmacology, not by convention. The achievable band is
//! [`LEVEL_MIN`, `LEVEL_MAX`] — asymmetric, derived from measured
//! concentration extremes and the measured EC50 — and neither rail
//! is a reachable state.
//!
//! ## Measured anchors
//!
//! - **EC50 = 560 nM** — dopamine's functional potency at D2-long,
//!   pEC50 6.25 in a [³⁵S]GTPγS assay (Gardner et al., *Br. J.
//!   Pharmacol.* 1998). D1-family EC50 is ~3–10× weaker; the scalar
//!   uses the D2-weighted effective value because D2 dominates the
//!   modeled reward/aversion readout (see `RECEPTOR_SUBTYPE_BALANCE`).
//! - **CONC_MIN = 0.5 nM** — trace extrasynaptic dopamine after
//!   vesicular depletion (reserpine/Parkinsonian floor). Below the
//!   lowest reliable ambient measurement (~7–20 nM striatal tonic)
//!   but nonzero: the transporter still reads ligand.
//! - **CONC_MAX = 1000 nM** — ~1 µM phasic burst ceiling in
//!   accumbens/striatum (burst firing "can reach as high as 1 µM";
//!   single-pulse cleft transients ~0.25 µM summate across bursts).
//!   Beyond this is pharmacological, not physiological.
//! - **HILL = 1.0** — measured Hill coefficients at D2 are ≈1.
//!
//! At these anchors the occupancy band is ≈ [0.0009, 0.641]: tonic
//! ~30 nM occupies ~5% of the pool, a maximal phasic burst ~64%.
//! `BASELINE` 0.35 corresponds to ~300 nM effective — an engaged,
//! above-tonic set-point the couplings were tuned around; it sits
//! well inside the physiological envelope.

pub const INDEX: usize = 0;
pub const NAME: &str = "dopamine";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal effective concentration (nM) — see module docs.
pub const EC50: f32 = 560.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological extrasynaptic concentration (nM).
pub const CONC_MIN: f32 = 0.5;
/// Highest physiological extrasynaptic concentration (nM).
pub const CONC_MAX: f32 = 1000.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.35;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.2;
/// [D1 (excitatory, Gs-coupled), D2 (inhibitory, Gi-coupled)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];

/// Fractional receptor occupancy at extrasynaptic concentration `conc`
/// (in [`UNIT`]). Hill isotherm; non-finite or negative input reads
/// as zero ligand.
#[inline]
pub fn occupancy(conc: f32) -> f32 {
    let c = crate::state::sanitize::finite_or(conc, 0.0).max(0.0);
    let ch = c.powf(HILL);
    let eh = EC50.powf(HILL);
    ch / (eh + ch)
}

/// Extrasynaptic concentration (in [`UNIT`]) producing occupancy
/// `level`. Levels at or above 1.0 are clamped just below saturation —
/// infinite concentration is not a physiological state.
#[inline]
pub fn concentration(level: f32) -> f32 {
    let l = crate::state::sanitize::finite_or(level, 0.0).clamp(0.0, 1.0 - 1e-6);
    EC50 * (l / (1.0 - l)).powf(1.0 / HILL)
}
