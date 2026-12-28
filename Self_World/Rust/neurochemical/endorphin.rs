//! Endorphin — analgesia, pleasure, dopamine disinhibition.
//! Paired with `Self_World/Python/limbic_system/endorphin.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the µ-opioid receptor
//! pool** — `occ = C^h / (EC50^h + C^h)` — the analgesic/reward
//! signal effectors transduce. β-endorphin is a burst transmitter:
//! often undetectable at baseline, pulsed by exercise, stress, and
//! reward. Achievable band [`LEVEL_MIN`, `LEVEL_MAX`] derives from
//! measured extremes and opioid potency.
//!
//! ## Measured anchors
//!
//! - **UNIT = pg/mL** (β-endorphin, plasma-equivalent). β-endorphin
//!   is frequently below assay detection at rest — the floor is
//!   genuinely near-zero, unlike tonic neurotransmitters.
//! - **EC50 = 10 pg/mL (effective).** µ-opioid receptor affinity for
//!   β-endorphin is ~nM (~3.5 pg/mL per nM by MW); effective
//!   half-max for circulating drive sits ~10 pg/mL.
//! - **CONC_MIN = 0.5 pg/mL** — residual trace; below typical
//!   detection but nonzero (constitutive POMC processing persists).
//! - **CONC_MAX = 200 pg/mL** — maximal exercise/stress pulse;
//!   beyond is exogenous opioid territory.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.05, 0.95]: the widest band in the panel —
//! endorphin is designed to swing from silent to saturated. Baseline
//! 0.25 inverts to ~3.3 pg/mL — low resting tone.

pub const INDEX: usize = 8;
pub const NAME: &str = "endorphin";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "pg/mL";
/// Half-maximal effective concentration (pg/mL) — see module docs.
pub const EC50: f32 = 10.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological residual concentration (pg/mL).
pub const CONC_MIN: f32 = 0.5;
/// Highest physiological pulse concentration (pg/mL).
pub const CONC_MAX: f32 = 200.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.25;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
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
