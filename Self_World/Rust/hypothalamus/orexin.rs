//! Orexin — hypocretin; wake-state stabilization and arousal drive.
//! Paired with `Self_World/Python/hypothalamus/orexin.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the orexin receptor pool**
//! (OX1R/OX2R-weighted) — `occ = C^h / (EC50^h + C^h)` — the
//! wake-stabilization signal effectors transduce. Orexin neurons are
//! wake-active and sleep-silent: this scalar carries strong
//! sleep-state dependence and is the flip-flop's stabilizing arm.
//! Achievable band [`LEVEL_MIN`, `LEVEL_MAX`] derives from measured
//! extremes and receptor potency.
//!
//! ## Measured anchors
//!
//! - **UNIT = pg/mL** (CSF hypocretin-1-equivalent).
//! - **EC50 = 200 pg/mL (effective).** Orexin receptor affinity is
//!   ~10–100 nM for orexin-A, but CSF levels (~100–500 pg/mL) sit
//!   far below — central orexin acts at synaptic concentrations
//!   orders above CSF. The effective half-max for the modeled
//!   arousal signal ~200 pg/mL.
//! - **CONC_MIN = 50 pg/mL** — sleep floor; narcoleptic-range trace.
//!   Orexin neurons silence in sleep but CSF peptide persists.
//! - **CONC_MAX = 500 pg/mL** — peak wake CSF level; beyond is
//!   pharmacological.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.20, 0.71]: orexin has a high floor — it is a
//! stabilizer, not an on/off switch. `BASELINE` 0.30 inverts to
//! ~86 pg/mL — low-normal wake tone.

pub const INDEX: usize = 15;
pub const NAME: &str = "orexin";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "pg/mL";
/// Half-maximal effective concentration (pg/mL) — see module docs.
pub const EC50: f32 = 200.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological concentration — sleep floor (pg/mL).
pub const CONC_MIN: f32 = 50.0;
/// Highest physiological wake concentration (pg/mL).
pub const CONC_MAX: f32 = 500.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);
pub const BASELINE: f32 = 0.30;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
/// [OX1R (excitatory), OX2R (wake-promoting)]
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
