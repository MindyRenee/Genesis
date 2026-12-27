//! BDNF — brain-derived neurotrophic factor; plasticity gate.
//! Paired with `Self_World/temporal_lobe/bdnf.py`.

pub const INDEX: usize = 11;
pub const NAME: &str = "bdnf";
pub const BASELINE: f32 = 0.45;
/// TrkB expression and BDNF synthesis adapt slowly.
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.3;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
