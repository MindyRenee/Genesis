//! Occipital lobe — early visual afferents and gamma phase-binding.
//!
//! Anatomy: the retinogeniculostriate pathway enters through the optic
//! nerve (subcortical branches to SCN, superior colliculus, pretectum,
//! and dLGN/TRN) and binds retinotopic features into coherent proto-object
//! assemblies in V1/V2 via Kuramoto gamma synchrony (Singer & von der Malsburg).
//!
//! The cortical visual hierarchy in Rust: the eye itself (`vision` —
//! the mathematical eye: optics, accommodation, pupil, neural retina,
//! eye movements, color, and the closed-loop `Eye`), the afferent
//! relay, the V1 binding stage, the Retinex illumination split, the
//! V1→V4 form analysis on the eye's ganglion maps, and the scene
//! readout. The Python-side `occipital_lobe` package builds the mind's
//! recognizers, learned ventral stream, and scene readout on these
//! Rust stages.
//!
//! - `vision` — the eye as mathematics: dioptric optics, accommodation,
//!   pupil, neural retina, eye movements, color, and the closed-loop
//!   `Eye`, composed from the `eye-rs` port.
//! - `optic_nerve` — retinal afferent channels, pupillary light reflex,
//!   ciliary lens accommodation, voluntary eyelid transmission, and TRN
//!   relay gain (`occipital_lobe::optic_nerve`).
//! - `gamma` — Kuramoto oscillator binding of colour/contiguity/similarity
//!   into coherent `ProtoObject` assemblies (Singer & von der Malsburg).
//! - `illumination` — Retinex light/surface decomposition of a frame:
//!   the chromatic-adapted image cortex actually analyses, the
//!   illuminant's colour and direction, and shadow candidates.
//! - `cortex` — the ventral form stream: oriented Gabor quadrature
//!   energy over the eye's ganglion maps pooled into the V4-like
//!   descriptor the learned stages (VTC → MTL) consume.
//! - `percept` — the cortical readout: the eye's `FrameState` plus the
//!   frame's own colour/layout statistics, packaged as the `ScenePercept`
//!   the mind's language engine speaks from.

pub mod cortex;
pub mod gamma;
pub mod illumination;
pub mod percept;
pub mod vision;

pub mod optic_nerve;
pub mod recognition;
pub use cortex::{FEATURE_DIM as VENTRAL_FEATURE_DIM, features as ventral_features};
pub use illumination::{Illumination, analyze_rgb24};
pub use percept::{ScenePercept, summarize as summarize_scene};
