//! Discord — the public place's structure: identity arithmetic,
//! rate physics, and channel topology.
//!
//! Mirror: `Outer_World.Python.discord` holds the written
//! description — the page, its lifecycle, and the transports that
//! carry it. The numbers live here: snowflakes, rate limits,
//! channel topology, and how the board packs its readings.

pub mod board;
pub mod channels;
pub mod ratelimit;
pub mod snowflake;
