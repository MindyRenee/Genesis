//! Games — adversarial search and the arcade's own mathematics:
//! game trees, minimax, alpha-beta, A*, plus what she remembers
//! of each game (TD learning), how she sees a board, and which
//! game is most tractable.
//!
//! Mirror: `Outer_World.Python.games` holds the written description —
//! the arcade, arena, directions she must discover.

pub mod arcade;
pub mod memory;
pub mod search;
pub mod sight;
pub mod tree;
