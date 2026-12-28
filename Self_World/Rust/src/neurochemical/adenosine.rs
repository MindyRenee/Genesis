//! Adenosine — sleep pressure, metabolic fatigue accumulation.
//! Paired with `Self_World/basal_forebrain/adenosine.py`.

pub const INDEX: usize = 10;
pub const NAME: &str = "adenosine";
pub const BASELINE: f32 = 0.20;
/// A1 receptors resist rapid downregulation (several-hour half-life).
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.3;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
