//! BDNF — brain-derived neurotrophic factor; plasticity gate.
//! Paired with `Self_World/Python/temporal_lobe/bdnf.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the TrkB receptor pool**
//! — `occ = C^h / (EC50^h + C^h)` — the plasticity-enabling signal
//! effectors transduce. BDNF is a trophic factor, not a fast
//! neurotransmitter: its dynamics are slow (hours–days), activity-
//! dependent, and it gates whether coincident activity can write
//! lasting change. Achievable band [`LEVEL_MIN`, `LEVEL_MAX`] derives
//! from measured serum/brain extremes.
//!
//! ## Measured anchors
//!
//! - **UNIT = ng/mL** (serum-equivalent). Serum BDNF ~10–30 ng/mL in
//!   healthy adults; exercise elevates it ~20–50% acutely;
//!   chronic stress/cortisol suppresses it.
//! - **EC50 = 15 ng/mL (effective).** TrkB binding affinity is
//!   ~nM-scale, but proBDNF must be cleaved and BDNF acts through
//!   volume transmission with rapid local clearance — the effective
//!   half-max for systemic plasticity signaling sits ~15 ng/mL,
//!   mid-normal serum range.
//! - **CONC_MIN = 5 ng/mL** — sustained-suppression floor (chronic
//!   stress, disuse). BDNF gates plasticity, so zero would mean no
//!   learning ever — the floor keeps a trace.
//! - **CONC_MAX = 50 ng/mL** — enriched ceiling (exercise +
//!   learning + SSRI-class elevation combined).
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.25, 0.77]: BDNF has the narrowest band in the
//! panel — it is a gain-setter, not a phasic signal. `BASELINE`
//! 0.45 inverts to ~12 ng/mL — low-normal serum tone.

pub const INDEX: usize = 11;
pub const NAME: &str = "bdnf";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "ng/mL";
/// Half-maximal effective concentration (ng/mL) — see module docs.
pub const EC50: f32 = 15.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological concentration — sustained suppression (ng/mL).
pub const CONC_MIN: f32 = 5.0;
/// Highest physiological enriched concentration (ng/mL).
pub const CONC_MAX: f32 = 50.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);
pub const BASELINE: f32 = 0.45;
/// TrkB expression and BDNF synthesis adapt slowly.
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.3;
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
