//! CRH — corticotropin-releasing hormone; upstream HPA stress drive.
//! Paired with `Self_World/hypothalamus/crh.py`.

pub const INDEX: usize = 14;
pub const NAME: &str = "crh";
pub const BASELINE: f32 = 0.0;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.5;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
