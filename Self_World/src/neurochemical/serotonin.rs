//! Serotonin — mood stability, impulse control, BDNF support.
//! Paired with `Self_World/brainstem/serotonin.py`.

pub const INDEX: usize = 1;
pub const NAME: &str = "serotonin";
pub const BASELINE: f32 = 0.40;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
/// [5-HT1A (anxiolytic), 5-HT2A (modulatory)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
