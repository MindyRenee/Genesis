//! Worlds — the organism's sensory/actuation boundary with the outer world.
//!
//! Mirrors `Outer_World/`:
//!
//! - `dyadic_model` — interlocutor affect and attunement dynamics
//!   (`daemon::dyadic_model`).
//! - `optic_nerve` — visual afferent boundary from the outer world
//!   (`occipital_lobe::optic_nerve`).

pub use crate::daemon::dyadic_model;
pub use crate::occipital_lobe::optic_nerve;
