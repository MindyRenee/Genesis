//! Cerebellum — forward prediction, sensorimotor timing, and coordination.
//!
//! Anatomy: the cerebellar cortex and deep nuclei run internal forward
//! models over efference copies of motor commands, comparing predicted
//! consequences against sensory reafference to smooth trajectories and
//! coordinate sub-second timing.
//!
//! Mirrors `Self_World/cerebellum/`:
//!
//! - `motor` — spatial and action motor-field decoding, softmax centroids,
//!   spread, and entropy (`field::motor`).
//! - `engine` — continuous-time local Jacobian, damping, saturation, and
//!   skew-symmetric spiral dynamics (`field::engine`).
//! - `adaptive` — adaptive interval gates driven by prediction/error demand
//!   (`daemon::adaptive`).

pub mod adaptive;
pub use crate::outer_world::field::engine;
pub use crate::outer_world::field::motor;
