//! Vasopressin — social vigilance, pair bonding, stress reactivity.
//! Paired with `Self_World/hypothalamus/vasopressin.py`.

pub const INDEX: usize = 13;
pub const NAME: &str = "vasopressin";
pub const BASELINE: f32 = 0.20;
/// Physiological floor for `level`. Basal AVP is ~1.5–5.6 pmol/L —
/// low but nonzero (tonic magnocellular activity). 0.03 sits under
/// basal tone.
pub const LEVEL_MIN: f32 = 0.03;
/// Physiological ceiling for `level`. Dehydration and social/stress
/// contexts raise AVP several-fold (pulsatile, like oxytocin) —
/// brief surges, not sustained states. 0.80 admits the surge
/// envelope.
pub const LEVEL_MAX: f32 = 0.80;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.6;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
