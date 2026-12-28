//! Acetylcholine — attention, encoding, cortical activation.
//! Paired with `Self_World/Python/basal_forebrain/acetylcholine.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the effective cortical
//! cholinergic pool** — `occ = C^h / (EC50^h + C^h)` — the attention
//! signal effectors transduce. Achievable band [`LEVEL_MIN`,
//! `LEVEL_MAX`] derives from measured concentration extremes and the
//! effective potency.
//!
//! ## Measured anchors
//!
//! - **UNIT = nM.** Cortical ambient ACh is genuinely nanomolar
//!   (~0.4–1.25 nM; iso flurane microdialysis). Microdialysis release
//!   assays report pmol/10 min — a rate, not a concentration; the nM
//!   scale is the physically meaningful one for occupancy.
//! - **CONC_MIN = 0.2 nM** — deep-sleep/atonia floor; below the
//!   lowest measured ambient but nonzero (tonic BF firing persists).
//! - **CONC_MAX = 10 nM** — maximal evoked release. Muscarinic
//!   antagonism + nicotinic co-activation drives cortical ACh
//!   "8- to 10-fold over basal" (Synapse 1994); at ~1 nM basal the
//!   ceiling is ~10 nM.
//! - **EC50 = 5 nM (effective).** Raw muscarinic affinity is
//!   micromolar-scale, but AChE is the fastest clearance in the
//!   panel and M2 autoreceptor feedback compresses the operating
//!   range — the *effective* half-max concentration for cortical
//!   drive sits near the middle of the evoked range, ~5 nM. This is
//!   an effective parameter, not a binding Kd.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.038, 0.67]: quiet rest occupies ~4%, maximal
//! evoked attention drive ~67%. `BASELINE` 0.35 inverts to ~2.7 nM —
//! an engaged attentional set-point.

pub const INDEX: usize = 3;
pub const NAME: &str = "acetylcholine";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal *effective* concentration (nM) — see module docs.
pub const EC50: f32 = 5.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological ambient concentration (nM).
pub const CONC_MIN: f32 = 0.2;
/// Highest physiological evoked concentration (nM).
pub const CONC_MAX: f32 = 10.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.35;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.2;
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
