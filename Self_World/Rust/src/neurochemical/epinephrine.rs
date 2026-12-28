//! Epinephrine — adrenaline; fast sympathetic stress response.
//! Paired with `Self_World/brainstem/epinephrine.py`.

pub const INDEX: usize = 16;
pub const NAME: &str = "epinephrine";
pub const BASELINE: f32 = 0.15;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.1;
/// [alpha-AR (vasoconstriction), beta-AR (cardiac)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
