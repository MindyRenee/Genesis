//! Serotonin — mood stability, impulse control, BDNF support.
//! Paired with `Self_World/Python/brainstem/serotonin.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional receptor occupancy** of the effective
//! 5-HT1A-weighted pool — `occ = C^h / (EC50^h + C^h)` — the signal
//! downstream effectors transduce. The achievable band
//! [`LEVEL_MIN`, `LEVEL_MAX`] derives from measured concentration
//! extremes and the measured EC50; neither rail is reachable.
//!
//! ## Measured anchors
//!
//! - **EC50 = 230 nM** — 5-HT's functional potency at 5-HT1A,
//!   pEC50 6.64±0.14 in a [³⁵S]GTPγS assay (Gobbi et al., *Int.
//!   J. Neuropsychopharmacol.* 2007). 5-HT1A is the high-affinity,
//!   mood-relevant arm; 5-HT2A sits ~1–2 orders weaker and is carried
//!   by `phasic_level`, not this tonic scalar.
//! - **CONC_MIN = 0.1 nM** — lowest reliable ambient 5-HT
//!   (microdialysis mPFC ~0.12–0.3 nM; NAc ~0.12 nM). Raphe neurons
//!   never fully silence, so the floor is trace, not zero.
//! - **CONC_MAX = 500 nM** — upper evoked range. Ambient striatal
//!   tonic is ~68 nM and phasic/drug-evoked release runs several-fold
//!   higher; ~500 nM is the top of normal physiology before
//!   pharmacological levels.
//! - **HILL = 1.0** — consistent with measured 5-HT1A dose-response.
//!
//! Occupancy band ≈ [0.0004, 0.685]: ambient tonic occupies <1%,
//! a maximal evoked surge ~69%. `BASELINE` 0.40 inverts to ~150 nM
//! effective — an engaged set-point within the evoked range.

pub const INDEX: usize = 1;
pub const NAME: &str = "serotonin";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal effective concentration (nM) at 5-HT1A — see docs.
pub const EC50: f32 = 230.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological ambient concentration (nM).
pub const CONC_MIN: f32 = 0.1;
/// Highest physiological evoked concentration (nM).
pub const CONC_MAX: f32 = 500.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.40;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
/// [5-HT1A (anxiolytic), 5-HT2A (modulatory)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];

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
