//! Infrastructure — the plumbing the regions stand on.
//!
//! Mirrors `Self_World/infrastructure/`. Not itself a brain region:
//! connective tissue — where state files live, and the memory-map
//! substrate the body's authoritative state rides on.
//!
//! ## What lives here
//!
//! - `data_dir` — canonical data-directory resolution (env override,
//!   per-checkout pin, XDG, home fallback) shared by every resolver.
//! - `backend` — the daemon's TCP surface: endpoint resolution and
//!   the peer-credential check that stands in for the socket file's
//!   owner-only permission.
//! - `mmap_state` — the memory-mapped state file machinery: volatile
//!   reads, page alignment, crash-safe open. The physical substrate
//!   `core_state` is written into.

pub mod backend;
pub mod continuity;
pub mod cpufreq;
pub mod data_dir;
pub mod mmap_state;
#[cfg(feature = "python")]
pub mod python_ext;
pub mod rtkit;
pub mod shared;
