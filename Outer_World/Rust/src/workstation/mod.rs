//! Workstation — the instruments' physics: how a pointer moves, how
//! a screen maps the world.
//!
//! Mirror: `Outer_World.Python.workstation` holds the written
//! description — desktop, environment, VM, web search. The motion
//! geometry, successor-map, and VM-state math lives here.

pub mod display;
pub mod environment;
pub mod kinematics;
pub mod vm;
