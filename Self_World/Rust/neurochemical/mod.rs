//! Neurochemical — the body's endocrine and neuromodulatory layer.
//!
//! Anatomy: major diffuse neuromodulator systems arise subcortically — dopamine
//! in the ventral tegmental area and substantia nigra, serotonin in
//! the raphe nuclei, norepinephrine in the locus coeruleus — while
//! the hypothalamus runs the endocrine axes (HPA cascade, the SCN
//! circadian oscillator) and the electrochemical milieu every neuron
//! bathes in. Cortical circuits also synthesize local transmitters and
//! influence these nuclei. Genesis's mind reads effective levels as
//! modulation — attention, consolidation, plasticity gains — never
//! authoring the concentrations themselves.
//!
//! ## What lives here
//!
//! The 18 chemical spec modules live in their anatomical homes —
//! `basal_ganglia::{dopamine, gaba}`, `brainstem::{serotonin,
//! norepinephrine, epinephrine}`, `basal_forebrain::{acetylcholine,
//! adenosine}`, `frontal_lobe::glutamate`, `hypothalamus::{cortisol,
//! oxytocin, histamine, vasopressin, crh, orexin, melatonin}`,
//! `limbic_system::{endorphin, endocannabinoid}`,
//! `temporal_lobe::bdnf` — mirroring `Self_World/Python/<region>/`
//! file-for-file. They are re-exported here so `neurochemical::<name>`
//! keeps resolving for the state vector, `spec::SPECS`, and callers.
//!
//! - `spec` — the written atlas: per-chemical `ChemicalSpec` rows
//!   assembled from each module's `INDEX` and kinetic constants.
//! - `neurochemical` — the 18-chemical state vector, coupling matrix,
//!   tonic/phasic dynamics, SCN circadian oscillator, ACTH cascade
//!   (`state::neurochemical`, the somatic ground truth).
//! - `ions` — the ion layer: resting concentrations, electrochemical
//!   gradients, membrane potential (`state::ions`).
//! - `hpa_development` — developmental tuning of the
//!   hypothalamic–pituitary–adrenal axis (`daemon::hpa_development`).

pub use crate::basal_forebrain::{acetylcholine, adenosine};
pub use crate::basal_ganglia::{dopamine, gaba};
pub use crate::brainstem::{epinephrine, norepinephrine, serotonin};
pub use crate::frontal_lobe::glutamate;
pub use crate::hypothalamus::{
    cortisol, crh, histamine, melatonin, orexin, oxytocin, vasopressin,
};
pub use crate::limbic_system::{endocannabinoid, endorphin};
pub use crate::temporal_lobe::bdnf;

pub mod spec;

pub use crate::daemon::hpa_development;
pub use crate::state::ions;
pub use crate::state::neurochemical;
