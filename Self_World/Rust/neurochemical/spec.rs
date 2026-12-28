//! Chemical registry — the table of contents for the 18 chemicals.
//!
//! Each chemical is a self-contained module (`dopamine.rs`,
//! `serotonin.rs`, …) that owns its physical specification: native
//! unit, receptor potency (EC50), Hill coefficient, measured
//! concentration extremes, occupancy↔concentration conversions, and
//! its homeostatic set-point. This file assembles those module
//! constants into a single indexed spec table — it is a registry,
//! not an enumeration of identities. A chemical's identity is its
//! module and its `INDEX` constant; nothing here redefines it.

use super::*;
use crate::state::NEUROCHEMICAL_COUNT;

/// The complete physical + dynamical specification of one chemical.
///
/// `level` throughout the system is **fractional receptor occupancy**
/// — `occ = C^h / (EC50^h + C^h)` — bounded by [`level_min`] /
/// [`level_max`], which derive from the chemical's measured
/// concentration range. Neither rail is a convention; both are
/// pharmacology.
pub struct ChemicalSpec {
    /// Canonical index — identical to the module's `INDEX` const.
    pub index: usize,
    /// Canonical lowercase name.
    pub name: &'static str,
    /// Native unit of [`UNIT`]-scaled concentrations ("nM", "pg/mL", …).
    pub unit: &'static str,
    /// Homeostatic set-point at birth (occupancy units).
    pub baseline: f32,
    /// Receptor sensitivity at birth (1.0 = normal).
    pub sensitivity: f32,
    /// Multiplier for the global receptor-adaptation rate.
    pub adaptation_multiplier: f32,
    /// Receptor subtype balance `[subtype_a, subtype_b]`.
    pub receptor_subtypes: [f32; 2],
    /// Physiological occupancy floor.
    pub level_min: f32,
    /// Physiological occupancy ceiling.
    pub level_max: f32,
    /// Hill isotherm: concentration → occupancy.
    pub occupancy: fn(f32) -> f32,
    /// Inverse Hill isotherm: occupancy → concentration.
    pub concentration: fn(f32) -> f32,
}

/// All 18 chemical specs, indexed by each module's `INDEX`.
pub const SPECS: [ChemicalSpec; NEUROCHEMICAL_COUNT] = [
    ChemicalSpec {
        index: dopamine::INDEX,
        name: dopamine::NAME,
        unit: dopamine::UNIT,
        baseline: dopamine::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: dopamine::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: dopamine::RECEPTOR_SUBTYPE_BALANCE,
        level_min: dopamine::LEVEL_MIN,
        level_max: dopamine::LEVEL_MAX,
        occupancy: dopamine::occupancy,
        concentration: dopamine::concentration,
    },
    ChemicalSpec {
        index: serotonin::INDEX,
        name: serotonin::NAME,
        unit: serotonin::UNIT,
        baseline: serotonin::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: serotonin::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: serotonin::RECEPTOR_SUBTYPE_BALANCE,
        level_min: serotonin::LEVEL_MIN,
        level_max: serotonin::LEVEL_MAX,
        occupancy: serotonin::occupancy,
        concentration: serotonin::concentration,
    },
    ChemicalSpec {
        index: norepinephrine::INDEX,
        name: norepinephrine::NAME,
        unit: norepinephrine::UNIT,
        baseline: norepinephrine::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: norepinephrine::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: norepinephrine::RECEPTOR_SUBTYPE_BALANCE,
        level_min: norepinephrine::LEVEL_MIN,
        level_max: norepinephrine::LEVEL_MAX,
        occupancy: norepinephrine::occupancy,
        concentration: norepinephrine::concentration,
    },
    ChemicalSpec {
        index: acetylcholine::INDEX,
        name: acetylcholine::NAME,
        unit: acetylcholine::UNIT,
        baseline: acetylcholine::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: acetylcholine::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: acetylcholine::RECEPTOR_SUBTYPE_BALANCE,
        level_min: acetylcholine::LEVEL_MIN,
        level_max: acetylcholine::LEVEL_MAX,
        occupancy: acetylcholine::occupancy,
        concentration: acetylcholine::concentration,
    },
    ChemicalSpec {
        index: gaba::INDEX,
        name: gaba::NAME,
        unit: gaba::UNIT,
        baseline: gaba::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: gaba::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: gaba::RECEPTOR_SUBTYPE_BALANCE,
        level_min: gaba::LEVEL_MIN,
        level_max: gaba::LEVEL_MAX,
        occupancy: gaba::occupancy,
        concentration: gaba::concentration,
    },
    ChemicalSpec {
        index: glutamate::INDEX,
        name: glutamate::NAME,
        unit: glutamate::UNIT,
        baseline: glutamate::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: glutamate::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: glutamate::RECEPTOR_SUBTYPE_BALANCE,
        level_min: glutamate::LEVEL_MIN,
        level_max: glutamate::LEVEL_MAX,
        occupancy: glutamate::occupancy,
        concentration: glutamate::concentration,
    },
    ChemicalSpec {
        index: cortisol::INDEX,
        name: cortisol::NAME,
        unit: cortisol::UNIT,
        baseline: cortisol::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: cortisol::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: cortisol::RECEPTOR_SUBTYPE_BALANCE,
        level_min: cortisol::LEVEL_MIN,
        level_max: cortisol::LEVEL_MAX,
        occupancy: cortisol::occupancy,
        concentration: cortisol::concentration,
    },
    ChemicalSpec {
        index: oxytocin::INDEX,
        name: oxytocin::NAME,
        unit: oxytocin::UNIT,
        baseline: oxytocin::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: oxytocin::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: oxytocin::RECEPTOR_SUBTYPE_BALANCE,
        level_min: oxytocin::LEVEL_MIN,
        level_max: oxytocin::LEVEL_MAX,
        occupancy: oxytocin::occupancy,
        concentration: oxytocin::concentration,
    },
    ChemicalSpec {
        index: endorphin::INDEX,
        name: endorphin::NAME,
        unit: endorphin::UNIT,
        baseline: endorphin::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: endorphin::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: endorphin::RECEPTOR_SUBTYPE_BALANCE,
        level_min: endorphin::LEVEL_MIN,
        level_max: endorphin::LEVEL_MAX,
        occupancy: endorphin::occupancy,
        concentration: endorphin::concentration,
    },
    ChemicalSpec {
        index: histamine::INDEX,
        name: histamine::NAME,
        unit: histamine::UNIT,
        baseline: histamine::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: histamine::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: histamine::RECEPTOR_SUBTYPE_BALANCE,
        level_min: histamine::LEVEL_MIN,
        level_max: histamine::LEVEL_MAX,
        occupancy: histamine::occupancy,
        concentration: histamine::concentration,
    },
    ChemicalSpec {
        index: adenosine::INDEX,
        name: adenosine::NAME,
        unit: adenosine::UNIT,
        baseline: adenosine::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: adenosine::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: adenosine::RECEPTOR_SUBTYPE_BALANCE,
        level_min: adenosine::LEVEL_MIN,
        level_max: adenosine::LEVEL_MAX,
        occupancy: adenosine::occupancy,
        concentration: adenosine::concentration,
    },
    ChemicalSpec {
        index: bdnf::INDEX,
        name: bdnf::NAME,
        unit: bdnf::UNIT,
        baseline: bdnf::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: bdnf::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: bdnf::RECEPTOR_SUBTYPE_BALANCE,
        level_min: bdnf::LEVEL_MIN,
        level_max: bdnf::LEVEL_MAX,
        occupancy: bdnf::occupancy,
        concentration: bdnf::concentration,
    },
    ChemicalSpec {
        index: endocannabinoid::INDEX,
        name: endocannabinoid::NAME,
        unit: endocannabinoid::UNIT,
        baseline: endocannabinoid::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: endocannabinoid::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: endocannabinoid::RECEPTOR_SUBTYPE_BALANCE,
        level_min: endocannabinoid::LEVEL_MIN,
        level_max: endocannabinoid::LEVEL_MAX,
        occupancy: endocannabinoid::occupancy,
        concentration: endocannabinoid::concentration,
    },
    ChemicalSpec {
        index: vasopressin::INDEX,
        name: vasopressin::NAME,
        unit: vasopressin::UNIT,
        baseline: vasopressin::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: vasopressin::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: vasopressin::RECEPTOR_SUBTYPE_BALANCE,
        level_min: vasopressin::LEVEL_MIN,
        level_max: vasopressin::LEVEL_MAX,
        occupancy: vasopressin::occupancy,
        concentration: vasopressin::concentration,
    },
    ChemicalSpec {
        index: crh::INDEX,
        name: crh::NAME,
        unit: crh::UNIT,
        baseline: crh::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: crh::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: crh::RECEPTOR_SUBTYPE_BALANCE,
        level_min: crh::LEVEL_MIN,
        level_max: crh::LEVEL_MAX,
        occupancy: crh::occupancy,
        concentration: crh::concentration,
    },
    ChemicalSpec {
        index: orexin::INDEX,
        name: orexin::NAME,
        unit: orexin::UNIT,
        baseline: orexin::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: orexin::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: orexin::RECEPTOR_SUBTYPE_BALANCE,
        level_min: orexin::LEVEL_MIN,
        level_max: orexin::LEVEL_MAX,
        occupancy: orexin::occupancy,
        concentration: orexin::concentration,
    },
    ChemicalSpec {
        index: epinephrine::INDEX,
        name: epinephrine::NAME,
        unit: epinephrine::UNIT,
        baseline: epinephrine::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: epinephrine::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: epinephrine::RECEPTOR_SUBTYPE_BALANCE,
        level_min: epinephrine::LEVEL_MIN,
        level_max: epinephrine::LEVEL_MAX,
        occupancy: epinephrine::occupancy,
        concentration: epinephrine::concentration,
    },
    ChemicalSpec {
        index: melatonin::INDEX,
        name: melatonin::NAME,
        unit: melatonin::UNIT,
        baseline: melatonin::BASELINE,
        sensitivity: 1.0,
        adaptation_multiplier: melatonin::RECEPTOR_ADAPTATION_MULTIPLIER,
        receptor_subtypes: melatonin::RECEPTOR_SUBTYPE_BALANCE,
        level_min: melatonin::LEVEL_MIN,
        level_max: melatonin::LEVEL_MAX,
        occupancy: melatonin::occupancy,
        concentration: melatonin::concentration,
    },
];

/// Look up a chemical's spec by index. Out-of-range indices clamp to
/// the last chemical — same defensive posture the old `from_u8` had.
#[inline]
pub fn spec(index: usize) -> &'static ChemicalSpec {
    &SPECS[index.min(NEUROCHEMICAL_COUNT - 1)]
}

/// Canonical name of the chemical at `index`.
#[inline]
pub fn name(index: usize) -> &'static str {
    spec(index).name
}

/// Physiological occupancy bounds `(min, max)` for the chemical at
/// `index`.
#[inline]
pub fn level_bounds(index: usize) -> (f32, f32) {
    (spec(index).level_min, spec(index).level_max)
}

/// Convert an occupancy level to physical concentration (in the
/// chemical's native unit).
#[inline]
pub fn concentration_at(index: usize, level: f32) -> f32 {
    (spec(index).concentration)(level)
}

/// Convert a physical concentration (native unit) to occupancy level.
#[inline]
pub fn level_at_concentration(index: usize, conc: f32) -> f32 {
    (spec(index).occupancy)(conc)
}
