//! Glutamate — primary excitatory neurotransmitter (E/I balance).
//! Paired with `Self_World/Python/frontal_lobe/glutamate.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the effective ionotropic
//! glutamate pool** — `occ = C^h / (EC50^h + C^h)` — the excitatory
//! drive effectors transduce. Glutamate is the E half of the E/I
//! axis: high-tonic, tightly clamped, narrow dynamic range. Achievable
//! band [`LEVEL_MIN`, `LEVEL_MAX`] derives from measured concentration
//! extremes and effective potency.
//!
//! ## Measured anchors
//!
//! - **UNIT = nM.** Ambient extracellular glutamate is micromolar:
//!   ~0.5–5 µM, clamped by astrocytic EAAT uptake; >10–20 µM is
//!   excitotoxic, not a signaling state.
//! - **EC50 = 2000 nM (2 µM, effective).** AMPA/Kainate and NMDA
//!   receptor potency spans ~1–10 µM depending on subtype and
//!   coincident depolarization (NMDA is a coincidence detector —
//!   its effective contribution rides on `phasic_level`). The tonic
//!   scalar's effective half-max sits mid-ambient.
//! - **CONC_MIN = 200 nM** — below the ambient floor (~0.5 µM);
//!   represents maximal suppression, still trace glutamate.
//! - **CONC_MAX = 6000 nM** — above ambient ceiling (~5 µM), covering
//!   phasic accumulation; beyond ~10 µM is excitotoxicity.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.09, 0.75]: even suppressed, ~9% residual
//! excitatory tone — cortex is never silent. `BASELINE` 0.60 inverts
//! to ~3 µM — high-normal ambient, matching glutamate's status as
//! the highest-baseline chemical.

pub const INDEX: usize = 5;
pub const NAME: &str = "glutamate";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal effective concentration (nM) — see module docs.
pub const EC50: f32 = 2000.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological ambient concentration (nM).
pub const CONC_MIN: f32 = 200.0;
/// Highest physiological ambient/phasic concentration (nM).
pub const CONC_MAX: f32 = 6000.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.60;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.0;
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
