//! Endocannabinoid — retrograde signaling, on-demand dampening.
//! Paired with `Self_World/Python/limbic_system/endocannabinoid.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the CB1 receptor pool**
//! — `occ = C^h / (EC50^h + C^h)` — the retrograde feedback signal
//! effectors transduce. Endocannabinoids are synthesized ON DEMAND
//! by postsynaptic depolarization (not stored in vesicles) and act
//! retrogradely to suppress presynaptic release — the brain's own
//! "turn it down" signal. Achievable band [`LEVEL_MIN`, `LEVEL_MAX`]
//! derives from measured extremes.
//!
//! ## Measured anchors
//!
//! - **UNIT = nM.** The scalar represents the 2-AG-dominant pool
//!   (2-AG is ~100–1000× more abundant than anandamide and carries
//!   most retrograde signaling).
//! - **EC50 = 50 nM (effective).** CB1 affinity: AEA ~30–100 nM,
//!   2-AG ~10–50 nM; MAGL/FAAH clearance is rapid. Effective
//!   half-max ~50 nM.
//! - **CONC_MIN = 1 nM** — quiescent floor; eCBs are genuinely
//!   near-absent at rest (on-demand synthesis only).
//! - **CONC_MAX = 500 nM** — acute stress/exercise ceiling; 2-AG
//!   reaches ~10–500 nM under these loads.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.02, 0.91]: the second-widest band — eCBs are
//! built to swing from silent to saturated. `BASELINE` 0.25 inverts
//! to ~17 nM — low resting tone.

pub const INDEX: usize = 12;
pub const NAME: &str = "endocannabinoid";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal effective concentration (nM) — see module docs.
pub const EC50: f32 = 50.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological concentration — quiescent floor (nM).
pub const CONC_MIN: f32 = 1.0;
/// Highest physiological stress/exercise concentration (nM).
pub const CONC_MAX: f32 = 500.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);
pub const BASELINE: f32 = 0.25;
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
