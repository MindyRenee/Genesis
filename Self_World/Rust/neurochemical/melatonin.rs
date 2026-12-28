//! Melatonin — circadian sleep-onset hormone.
//! Paired with `Self_World/Python/hypothalamus/melatonin.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the melatonin receptor
//! pool** (MT1/MT2-weighted) — `occ = C^h / (EC50^h + C^h)` — the
//! sleep-onset signal effectors transduce. Melatonin has the
//! largest *rhythmic* dynamic range in the panel: a ~10–20×
//! circadian swing driven by the pineal oscillator, not by neural
//! activity. Achievable band [`LEVEL_MIN`, `LEVEL_MAX`] derives from
//! measured plasma extremes and receptor potency.
//!
//! ## Measured anchors
//!
//! - **UNIT = pg/mL** (plasma). Daytime ~3–5 pg/mL; nocturnal peak
//!   ~18–200 pg/mL (3 AM maximum).
//! - **EC50 = 50 pg/mL (effective).** MT1/MT2 affinity ~0.1–1 nM;
//!   melatonin MW 232 → 50 pg/mL ≈ 0.2 nM — mid-affinity range.
//!   Effective half-max for sleep-onset signaling ~50 pg/mL.
//! - **CONC_MIN = 3 pg/mL** — daytime nadir; pineal output never
//!   fully stops but drops to assay-floor levels.
//! - **CONC_MAX = 200 pg/mL** — nocturnal peak; beyond is
//!   pharmacological dosing.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.06, 0.80]: day occupies ~6%, night ~80% —
//! the clean circadian on/off the sleep cycle reads. `BASELINE`
//! 0.10 inverts to ~5.6 pg/mL — daytime nadir tone.

pub const INDEX: usize = 17;
pub const NAME: &str = "melatonin";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "pg/mL";
/// Half-maximal effective concentration (pg/mL) — see module docs.
pub const EC50: f32 = 50.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological concentration — daytime nadir (pg/mL).
pub const CONC_MIN: f32 = 3.0;
/// Highest physiological nocturnal-peak concentration (pg/mL).
pub const CONC_MAX: f32 = 200.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);
pub const BASELINE: f32 = 0.10;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.4;
/// [MT1 (sleep onset), MT2 (circadian phase-shift)]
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
