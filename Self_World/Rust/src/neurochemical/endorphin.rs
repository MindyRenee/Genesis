//! Endorphin — analgesia, pleasure, dopamine disinhibition.
//! Paired with `Self_World/limbic_system/endorphin.py`.

pub const INDEX: usize = 8;
pub const NAME: &str = "endorphin";
pub const BASELINE: f32 = 0.25;
/// Physiological floor for `level`. β-endorphin is frequently
/// undetectable in normal plasma at baseline (it is not a tonic
/// signal — it is released in pulses by exercise, stress, and
/// reward). The scalar keeps a small tonic analogue; 0.02 admits
/// near-absence without pinning at literal zero.
pub const LEVEL_MIN: f32 = 0.02;
/// Physiological ceiling for `level`. Runner's-high/exercise
/// surges and opioid-peptide stress release are the largest
/// physiological excursions (~order-of-magnitude over basal);
/// sustained saturation is pathological. 0.80 stays in the
/// signaling regime.
pub const LEVEL_MAX: f32 = 0.80;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
