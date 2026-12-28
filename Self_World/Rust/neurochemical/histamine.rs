//! Histamine — wake promotion, tuberomammillary arousal drive.
//! Paired with `Self_World/Python/hypothalamus/histamine.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the effective histamine
//! receptor pool** (H1-dominant) — `occ = C^h / (EC50^h + C^h)` — the
//! arousal signal effectors transduce. TMN histamine neurons are
//! wake-active and REM-silent, so this scalar carries a strong
//! sleep-state dependence. Achievable band [`LEVEL_MIN`, `LEVEL_MAX`]
//! derives from measured extremes and receptor potency.
//!
//! ## Measured anchors
//!
//! - **UNIT = nM.** Brain histamine operates in the low-nanomolar
//!   range; CSF histamine rises measurably with sleep deprivation.
//! - **EC50 = 300 nM (effective).** H1 receptor potency for histamine
//!   is ~micromolar-scale in vitro, but HDC clearance (histaminase +
//!   HNMT) and extrasynaptic volume transmission compress the
//!   operating range — effective half-max ~300 nM.
//! - **CONC_MIN = 10 nM** — sleep/REM floor; TMN neurons silence but
//!   residual histamine persists (long half-life, glial release).
//! - **CONC_MAX = 1000 nM** — sleep-deprivation ceiling; CSF histamine
//!   roughly doubles-to-triples with prolonged wake.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.03, 0.77]: sleep occupies ~3%, deprivation
//! ~77%. `BASELINE` 0.30 inverts to ~130 nM — normal wake tone.

pub const INDEX: usize = 9;
pub const NAME: &str = "histamine";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal effective concentration (nM) — see module docs.
pub const EC50: f32 = 300.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological concentration — sleep/REM floor (nM).
pub const CONC_MIN: f32 = 10.0;
/// Highest physiological sleep-deprivation concentration (nM).
pub const CONC_MAX: f32 = 1000.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.30;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.0;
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
