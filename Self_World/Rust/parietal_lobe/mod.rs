//! Parietal lobe — spatial computation, exact mathematics, and motor fields.
//!
//! Anatomy: the intraparietal sulcus (IPS) and superior/inferior parietal
//! lobules form the brain's dorsal spatial-numerical substrate — magnitude,
//! exact mathematical structure, coordinate transformations, and the
//! frontoparietal reach/grasp motor fields.
//!
//! Mirrors `Self_World/parietal_lobe/` (the word and symbolic
//! routing layer):
//!
//! - `math` — the pure machine computation twins of `parietal_lobe/math/*`
//!   (`abstract_algebra`, `algebra`, `arithmetic`, `axioms`, `calculus`,
//!   `combinatorics`, `complex_analysis`, `discrete`, `geometry`,
//!   `linear_algebra`, `number_sense`, `number_theory`, `proof`,
//!   `real_analysis`, `statistics`, `topology`, `trig`).
//! - `spatial` — the grid substrate and pure transform-group math the
//!   induction search computes over (twin of `parietal_lobe/grid.py`
//!   and the scene-free primitives of `parietal_lobe/transforms.py`).
//! - `motor` — distributed spatial and action motor fields (`field::motor`)
//!   decoded over the canonical 64×64 grid.
//! - `tensor_slab` — the named multidimensional field store (`daemon::tensor_slab`)
//!   through which spatial and motor fields are exchanged.

/// The pure machine-computation domains — twins of
/// `Self_World/Python/parietal_lobe/math/*`.
pub mod math;

/// The drawing hand — the channel→dial wiring that lets waves and
/// feeling reach the easel without anyone assigning them meanings.
pub mod hand;

/// The spatial substrate — the grid field and the transformation
/// group's pure members the induction search computes over.
pub mod spatial;

pub mod tensor_slab;
pub use crate::outer_world::field::motor;
pub use math::{
    abstract_algebra, algebra, arithmetic, axioms, calculus, combinatorics, complex_analysis,
    discrete, geometry, linear_algebra, number_sense, number_theory, proof, real_analysis,
    statistics, topology, trig,
};
pub use spatial::SpatialGrid;
