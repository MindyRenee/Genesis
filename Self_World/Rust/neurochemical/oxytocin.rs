//! Oxytocin — social bonding, trust, stress buffering.
//! Paired with `Self_World/Python/hypothalamus/oxytocin.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the oxytocin receptor
//! pool** — `occ = C^h / (EC50^h + C^h)` — the affiliation signal
//! effectors transduce. Achievable band [`LEVEL_MIN`, `LEVEL_MAX`]
//! derives from measured concentration extremes and receptor
//! potency.
//!
//! ## Measured anchors
//!
//! - **UNIT = pmol/L** (plasma-equivalent). Oxytocin is one of the
//!   most potent signals in the panel — picomolar basal levels drive
//!   real receptor occupancy because the OT receptor evolved for
//!   exactly this range.
//! - **EC50 = 5 pmol/L (effective).** OT receptor binding affinity
//!   is low-picomolar-to-femtomolar in vitro, but plasma delivery is
//!   ~1–4 pmol/L basal with surges ~10–20×; the effective
//!   half-max for systemic signaling sits ~5 pmol/L.
//! - **CONC_MIN = 0.5 pmol/L** — trace floor; basal never reaches
//!   zero but dips near assay limits in isolation.
//! - **CONC_MAX = 50 pmol/L** — bonding/parturition-class surge,
//!   ~10–20× basal; beyond is pharmacological.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.09, 0.91]: basal occupies ~9–40%, surges
//! approach saturation. `BASELINE` 0.25 inverts to ~1.7 pmol/L —
//! low-basal affiliation tone.

pub const INDEX: usize = 7;
pub const NAME: &str = "oxytocin";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "pmol/L";
/// Half-maximal effective concentration (pmol/L) — see module docs.
pub const EC50: f32 = 5.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological basal concentration (pmol/L).
pub const CONC_MIN: f32 = 0.5;
/// Highest physiological surge concentration (pmol/L).
pub const CONC_MAX: f32 = 50.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.25;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.7;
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
