//! Epinephrine — adrenaline; fast sympathetic stress response.
//! Paired with `Self_World/Python/brainstem/epinephrine.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the adrenergic receptor
//! pool** (α/β-weighted) — `occ = C^h / (EC50^h + C^h)` — the
//! fight-or-flight signal effectors transduce. Epinephrine is the
//! fastest, shortest-lived stress chemical: adrenal medulla release,
//! seconds-scale clearance. Achievable band [`LEVEL_MIN`, `LEVEL_MAX`]
//! derives from measured plasma extremes and receptor potency.
//!
//! ## Measured anchors
//!
//! - **UNIT = pg/mL** (plasma). Resting epinephrine ~10–80 pg/mL —
//!   frequently near assay floor; fight-or-flight surges 10–50×.
//! - **EC50 = 500 pg/mL (effective).** β2-adrenoceptor affinity for
//!   epinephrine is ~5–20 nM (~900–3600 pg/mL by MW 183); α-receptors
//!   are weaker. Effective half-max for the modeled sympathetic
//!   signal ~500 pg/mL.
//! - **CONC_MIN = 10 pg/mL** — quiescent floor; often undetectable.
//! - **CONC_MAX = 2000 pg/mL** — maximal sympathetic surge ceiling;
//!   beyond is pheochromocytoma territory.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.02, 0.80]: the largest fold-change in the
//! panel — epinephrine is designed to swing from silent to strong.
//! `BASELINE` 0.15 inverts to ~88 pg/mL — resting plasma tone.

pub const INDEX: usize = 16;
pub const NAME: &str = "epinephrine";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "pg/mL";
/// Half-maximal effective concentration (pg/mL) — see module docs.
pub const EC50: f32 = 500.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological concentration — quiescent floor (pg/mL).
pub const CONC_MIN: f32 = 10.0;
/// Highest physiological sympathetic-surge concentration (pg/mL).
pub const CONC_MAX: f32 = 2000.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);
pub const BASELINE: f32 = 0.15;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.1;
/// [alpha-AR (vasoconstriction), beta-AR (cardiac)]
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
