//! Vasopressin — social vigilance, pair bonding, stress reactivity.
//! Paired with `Self_World/Python/hypothalamus/vasopressin.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the vasopressin receptor
//! pool** (V1a/V2-weighted) — `occ = C^h / (EC50^h + C^h)` — the
//! social-memory/stress signal effectors transduce. Vasopressin is
//! pulsatile like oxytocin but tuned to social recognition and
//! osmotic stress rather than affiliation. Achievable band
//! [`LEVEL_MIN`, `LEVEL_MAX`] derives from measured extremes.
//!
//! ## Measured anchors
//!
//! - **UNIT = pmol/L** (plasma-equivalent). Basal AVP ~1.5–5.6 pmol/L.
//! - **EC50 = 5 pmol/L (effective).** V1a receptor affinity is
//!   sub-nanomolar in vitro but delivery is picomolar-range and
//!   pulsatile; effective half-max for systemic signaling ~5 pmol/L.
//! - **CONC_MIN = 0.5 pmol/L** — low-basal floor.
//! - **CONC_MAX = 30 pmol/L** — dehydration/social-stress surge,
//!   several-fold over basal; beyond is pharmacological.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.09, 0.86]: basal occupies ~9–50%, surges
//! ~86%. `BASELINE` 0.20 inverts to ~1.25 pmol/L — low resting tone.

pub const INDEX: usize = 13;
pub const NAME: &str = "vasopressin";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "pmol/L";
/// Half-maximal effective concentration (pmol/L) — see module docs.
pub const EC50: f32 = 5.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological basal concentration (pmol/L).
pub const CONC_MIN: f32 = 0.5;
/// Highest physiological surge concentration (pmol/L).
pub const CONC_MAX: f32 = 30.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);
pub const BASELINE: f32 = 0.20;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.6;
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
