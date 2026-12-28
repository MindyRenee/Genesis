//! GABA — primary inhibitory neurotransmitter (E/I balance).
//! Paired with `Self_World/Python/basal_ganglia/gaba.py`.
//!
//! # Physical semantics
//!
//! `level` is the **fractional occupancy of the effective GABA_A
//! pool** — `occ = C^h / (EC50^h + C^h)` — the inhibitory drive
//! effectors transduce. GABA is special: it IS the tonic inhibitor,
//! so its floor is high and its dynamic range is narrow — the
//! achievable band [`LEVEL_MIN`, `LEVEL_MAX`] sits high on the scale
//! by design. Neither rail is reachable.
//!
//! ## Measured anchors
//!
//! - **UNIT = nM.** Ambient extracellular GABA is micromolar:
//!   ~0.1–2 µM tonic (100–2000 nM) — orders of magnitude above the
//!   monoamines because GABA_A δ-subunit extrasynaptic receptors
//!   evolved to read exactly this ambient pool.
//! - **EC50 = 1000 nM (1 µM, effective).** Extrasynaptic GABA_A δ
//!   receptors — the carriers of tonic inhibition — half-activate in
//!   the ~0.5–2 µM ambient range; synaptic γ receptors need ~10–50×
//!   more but are driven by phasic_level, not this tonic scalar.
//! - **CONC_MIN = 50 nM** — below the lowest measured ambient
//!   (~100 nM); represents maximal disinhibition, still trace GABA.
//! - **CONC_MAX = 4000 nM** — above the ambient ceiling (~2 µM),
//!   covering phasic extrasynaptic accumulation; beyond ~10 µM is
//!   pharmacological.
//! - **HILL = 1.0.**
//!
//! Occupancy band ≈ [0.048, 0.80]: even maximal disinhibition keeps
//! ~5% residual inhibition — real brains are never disinhibited to
//! zero. `BASELINE` 0.50 inverts to ~1 µM — mid-ambient, exactly the
//! tonic-inhibition operating point.

pub const INDEX: usize = 4;
pub const NAME: &str = "gaba";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Half-maximal effective concentration (nM) at extrasynaptic GABA_A — see docs.
pub const EC50: f32 = 1000.0;
/// Hill coefficient of the concentration→occupancy isotherm.
pub const HILL: f32 = 1.0;
/// Lowest physiological ambient concentration (nM).
pub const CONC_MIN: f32 = 50.0;
/// Highest physiological ambient/phasic concentration (nM).
pub const CONC_MAX: f32 = 4000.0;
/// Physiological occupancy floor — `occupancy(CONC_MIN)`.
pub const LEVEL_MIN: f32 = CONC_MIN / (CONC_MIN + EC50);
/// Physiological occupancy ceiling — `occupancy(CONC_MAX)`.
pub const LEVEL_MAX: f32 = CONC_MAX / (CONC_MAX + EC50);

pub const BASELINE: f32 = 0.50;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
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
