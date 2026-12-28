//! CRH — corticotropin-releasing hormone; upstream HPA stress drive.
//! Paired with `Self_World/Python/hypothalamus/crh.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the CRH receptor pool**
//! — `occ = C^h / (EC50^h + C^h)` — by the modeled stress-drive
//! signal. Like cortisol, this scalar represents the *stress-axis
//! increment* above tonic pulsatile drive, so zero is a genuine
//! physiological state.
//!
//! ## Measured anchors
//!
//! - **UNIT = pg/mL** (plasma-equivalent).
//! - **EC50 = 20 pg/mL (effective).** Peripheral CRH is pulsatile at
//!   ~6–28 pg/mL basal; the modeled increment's half-max sits at
//!   ~20 pg/mL, within the upper basal range — CRH acts at
//!   picomolar-to-low-nanomolar receptor affinity but is cleared
//!   rapidly, so effective drive concentrates in pulses.
//! - **CONC_MIN = 0 pg/mL** — no stress increment (literal zero is
//!   physiological for this modeled quantity).
//! - **CONC_MAX = 150 pg/mL** — marked stress ceiling. CRH surges
//!   several-fold over basal under acute stress; ~150 pg/mL is the
//!   top of the physiological pulse range.
//! - **HILL = 1.0.**
//!
//! Occupancy band = [0.0, 0.88]: floor reachable (zero increment),
//! ceiling leaves ~12% reserve. `BASELINE` 0.0 inverts to zero —
//! the unstressed set-point.

pub const INDEX: usize = 14;
pub const NAME: &str = "crh";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "pg/mL";
/// Half-maximal effective concentration (pg/mL) — see module docs.
pub const EC50: f32 = 20.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest modeled stress-drive — literal zero is physiological here.
pub const CONC_MIN: f32 = 0.0;
/// Highest physiological stress-drive concentration (pg/mL).
pub const CONC_MAX: f32 = 150.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)` = 0.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.0;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.5;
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
