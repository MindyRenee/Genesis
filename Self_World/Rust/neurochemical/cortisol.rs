//! Cortisol — HPA axis stress-drive state and MR/GR plasticity modulation.
//! Paired with `Self_World/Python/hypothalamus/cortisol.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the glucocorticoid
//! receptor pool** — `occ = C^h / (EC50^h + C^h)` — by the modeled
//! stress-axis signal. This scalar represents the *stress-drive
//! component* of cortisol, not total plasma cortisol: a healthy
//! brain always carries circadian cortisol tone, but the modeled
//! quantity is the allostatic increment above that operating point.
//! Zero is therefore a genuine physiological state here — the one
//! chemical whose floor is literal.
//!
//! ## Measured anchors
//!
//! - **UNIT = nmol/L** (total-plasma-equivalent).
//! - **EC50 = 300 nmol/L (effective).** Only ~5% of plasma cortisol
//!   is free (CBG-bound); free GR Kd is ~15–30 nM. In total-plasma
//!   units the effective half-max sits ~300 nmol/L — mid-range of
//!   the circadian+stress dynamic range.
//! - **CONC_MIN = 0 nmol/L** — zero modeled stress increment.
//!   Physiologically exact for this quantity (unlike tonic
//!   neurotransmitters, which never reach zero).
//! - **CONC_MAX = 700 nmol/L** — extreme-stress ceiling. Total plasma
//!   cortisol peaks ~690 nmol/L (~25 µg/dL) under maximal
//!   circadian+stress load; beyond is Cushing's pathology.
//! - **HILL = 1.0.**
//!
//! Occupancy band = [0.0, 0.70]: the floor is reachable because the
//! modeled quantity genuinely can be zero; the ceiling keeps ~30%
//! receptor reserve even at peak stress. `BASELINE` 0.0 inverts to
//! zero increment — the unstressed set-point.

pub const INDEX: usize = 6;
pub const NAME: &str = "cortisol";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nmol/L";
/// Half-maximal effective concentration (nmol/L, total-plasma-equivalent) — see docs.
pub const EC50: f32 = 300.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest modeled stress-drive — literal zero is physiological here.
pub const CONC_MIN: f32 = 0.0;
/// Highest physiological stress-drive concentration (nmol/L).
pub const CONC_MAX: f32 = 700.0;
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
