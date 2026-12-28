//! Norepinephrine — arousal, vigilance, orienting response.
//! Paired with `Self_World/Python/brainstem/norepinephrine.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional receptor occupancy** of the effective
//! postsynaptic adrenergic pool — `occ = C^h / (EC50^h + C^h)` — the
//! arousal signal effectors transduce. The α2 autoreceptor (the
//! high-affinity *inhibitory* arm, Ki ~56 nM) is a release brake, not
//! the readout; it is modeled through the coupling dynamics, not this
//! scalar. Achievable band [`LEVEL_MIN`, `LEVEL_MAX`] derives from
//! measured concentration extremes and effective potency.
//!
//! ## Measured anchors
//!
//! - **EC50 = 50 nM** — effective postsynaptic potency across the
//!   adrenergic family: β1 functional EC50 ~30 nM, α2 Ki ~56 nM,
//!   α1 Ki ~330 nM (ChEMBL CHEMBL1437; Selleck datasheet). NE is a
//!   low-occupancy, high-gain volume-transmission signal — cortical
//!   tonic (~0.1–1 nM) occupies <2% of the pool.
//! - **CONC_MIN = 0.05 nM** — near-silent floor. LC firing all but
//!   ceases in REM sleep and atonic states; residual ~0.05 nM is the
//!   trace floor below measured tonic.
//! - **CONC_MAX = 250 nM** — upper evoked range. LC stimulation
//!   produces 43–127 nM extracellular peaks (voltammetry, Journal of
//!   Neurochemistry 2000); stress/exercise drive approaches ~250 nM
//!   before pharmacological levels.
//! - **HILL = 1.0** — standard for aminergic GPCR signaling.
//!
//! Occupancy band ≈ [0.001, 0.833]: quiet wake occupies ~1%, a maximal
//! LC discharge ~83%. `BASELINE` 0.30 inverts to ~21 nM effective —
//! an engaged, above-tonic arousal set-point.

pub const INDEX: usize = 2;
pub const NAME: &str = "norepinephrine";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal effective concentration (nM) — see module docs.
pub const EC50: f32 = 50.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological concentration — REM/off floor (nM).
pub const CONC_MIN: f32 = 0.05;
/// Highest physiological evoked concentration (nM).
pub const CONC_MAX: f32 = 250.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.30;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.1;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];

/// Fractional receptor occupancy at concentration `conc` (in [`UNIT`]).
#[inline]
pub fn occupancy(conc: f32) -> f32 {
    let c = crate::state::sanitize::finite_or(conc, 0.0).max(0.0);
    let ch = c.powf(HILL);
    let eh = EC50.powf(HILL);
    ch / (eh + ch)
}

/// Concentration (in [`UNIT`]) producing occupancy `level`.
#[inline]
pub fn concentration(level: f32) -> f32 {
    let l = crate::state::sanitize::finite_or(level, 0.0).clamp(0.0, 1.0 - 1e-6);
    EC50 * (l / (1.0 - l)).powf(1.0 / HILL)
}
