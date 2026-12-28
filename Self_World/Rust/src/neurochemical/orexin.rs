//! Orexin — hypocretin; wake-state stabilization and arousal drive.
//! Paired with `Self_World/hypothalamus/orexin.py`.

pub const INDEX: usize = 15;
pub const NAME: &str = "orexin";
pub const BASELINE: f32 = 0.30;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
/// [OX1R (excitatory), OX2R (wake-promoting)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
