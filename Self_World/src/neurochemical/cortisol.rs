//! Cortisol — HPA axis stress-drive state and MR/GR plasticity modulation.
//! Paired with `Self_World/hypothalamus/cortisol.py`.

pub const INDEX: usize = 6;
pub const NAME: &str = "cortisol";
pub const BASELINE: f32 = 0.0;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.5;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
