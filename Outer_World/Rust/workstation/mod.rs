//! Workstation — the instruments' physics: how a pointer moves, how
//! a screen maps the world.
//!
//! Mirror: `Outer_World.Python.workstation` holds the written
//! description — desktop, environment, web search. The motion
//! geometry and successor-map math lives here.

pub mod display;
pub mod environment;
pub mod kinematics;
pub mod pointer;
pub use pointer::pointer_path;
