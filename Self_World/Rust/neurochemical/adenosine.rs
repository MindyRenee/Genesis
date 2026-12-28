//! Adenosine — sleep pressure, metabolic fatigue accumulation.
//! Paired with `Self_World/Python/basal_forebrain/adenosine.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the effective adenosine
//! receptor pool** — `occ = C^h / (EC50^h + C^h)` — the sleep-pressure
//! signal effectors transduce. Adenosine is special: it is a
//! metabolic byproduct with **one-way accumulation** (Process S) —
//! it rises during wake and only clears via glymphatic/enzymatic
//! degradation during sleep. Negative impulses are rejected by
//! design; the level can never be driven down by stimulation.
//!
//! ## Measured anchors
//!
//! - **UNIT = nM.** Awake extracellular adenosine ~30 nM; CSF
//!   40–90 nM; microdialysis reports 0.8–2100 nM depending on
//!   method (flow rate, region, anesthesia).
//! - **EC50 = 100 nM (effective, A2A-weighted).** A1 receptors have
//!   the highest affinity (1–10 nM) but saturate at tonic levels —
//!   they are the inhibitory brake, already ~75–95% occupied at
//!   30 nM. A2A (~30 nM affinity) is the graded arm that reads
//!   sleep pressure. The scalar's effective half-max sits at ~100 nM
//!   so the level tracks the *unoccupied reserve* of the A2A arm.
//! - **CONC_MIN = 10 nM** — well-rested floor; below this, sleep
//!   pressure is nil and A1 tone alone remains.
//! - **CONC_MAX = 1900 nM** — upper microdialysis-observed range
//!   under prolonged wakefulness (meta-analysis ceiling ~2100 nM).
//!   Required so occupancy can reach ~0.95 — Process S's documented
//!   asymptote; a tighter ceiling would cap her sleep pressure.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.09, 0.95]: rested occupies ~9%, maximal
//! deprivation ~95%. `BASELINE` 0.20 inverts to ~25 nM — matching
//! the measured ~30 nM awake tonic.

pub const INDEX: usize = 10;
pub const NAME: &str = "adenosine";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal effective concentration (nM, A2A-weighted) — see docs.
pub const EC50: f32 = 100.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological concentration — well-rested floor (nM).
pub const CONC_MIN: f32 = 10.0;
/// Highest physiological sleep-deprivation concentration (nM).
pub const CONC_MAX: f32 = 1900.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);
pub const BASELINE: f32 = 0.20;
/// A1 receptors resist rapid downregulation (several-hour half-life).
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
