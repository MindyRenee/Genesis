//! Genesis — the core state schema and subcognitive foundation.
//!
//! ## Layout
//!
//! The organism is organized into three worlds —
//! `Self_World/` (the physical self — brain regions,
//! neurochemistry, the body), `Inner_World/` (the
//! non-physical phenomena — field, waves, dreams, thoughts), and
//! `Outer_World/` (the environment). `Self_World/Rust/`
//! presents the body's anatomy the same way `Self_World/Python/`
//! does — region for region; the `outer_world` and `inner_world`
//! modules reach into `Outer_World/Rust/` and `Inner_World/Rust/`
//! the same way.
//! The implementation lives in `daemon`, `state`, `store`,
//! `cognition`, `field`, and `math`; the region modules
//! (`basal_forebrain`, `basal_ganglia`, `brainstem`, `cerebellum`,
//! `frontal_lobe`, `hypothalamus`, `insula`, `limbic_system`,
//! `memory`, `neurochemical`, `occipital_lobe`, `parietal_lobe`,
//! `self_`, `sleep`, `temporal_lobe`, `thalamus`, `tools`,
//! `infrastructure`, `worlds`) re-export those modules under the
//! structure they implement, so the crate reads the same way the
//! mind does: open `Self_World/Rust/` and the regions are what you
//! see — the same regions `Self_World/Python/` names in words.

// ─── The body, by region ─────────────────────────────────────────
// Anatomical view of the implementation below — re-exports only,
// no code moves. See each region's mod.rs for what lives there.
pub mod basal_forebrain;
pub mod basal_ganglia;
pub mod brainstem;
pub mod cerebellum;
pub mod frontal_lobe;
pub mod hypothalamus;
pub mod infrastructure;
pub mod insula;
pub mod limbic_system;
pub mod memory;
pub mod neurochemical;
pub mod occipital_lobe;
pub mod parietal_lobe;
pub mod self_;
pub mod sleep;
pub mod temporal_lobe;
pub mod thalamus;
pub mod tools;
pub mod worlds;

// ─── The outer world ─────────────────────────────────────────────
// The environment's mathematical body — a module of this crate, not
// a crate of its own: the worlds are labels, not crates. Its files
// stay under Outer_World/Rust/ so the on-disk tree mirrors
// Outer_World/Python/ region for region.
#[path = "../../Outer_World/Rust/mod.rs"]
pub mod outer_world;

// ─── The inner world ────────────────────────────────────────────
// The non-physical phenomena — the emergent rhythms the coupled
// substrate produces, measured read-only. Same rule as the outer
// world: a module of this crate, files under Inner_World/Rust/.
#[path = "../../Inner_World/Rust/mod.rs"]
pub mod inner_world;

// ─── Implementation ──────────────────────────────────────────────
pub mod cognition;
pub mod daemon;
pub mod field;
#[cfg(feature = "python")]
pub use crate::infrastructure::python_ext;
pub use crate::infrastructure::{data_dir, shared};
pub use crate::parietal_lobe::math;
pub mod state;
pub mod store;

pub use field::{
    BraidTrajectory, FieldError, GaugeTransport, GlobalField, StereographicSphere, SubsystemLayer,
    SystemEngine, SystemFiber, Vector,
};
pub use infrastructure::data_dir::data_dir;
pub use state::GenesisCoreState;
pub use store::{MmapState, StateFileError};
