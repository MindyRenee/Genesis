//! Melatonin — circadian sleep-onset hormone.
//! Paired with `Self_World/hypothalamus/melatonin.py`.

pub const INDEX: usize = 17;
pub const NAME: &str = "melatonin";
pub const BASELINE: f32 = 0.10;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.4;
/// [MT1 (sleep onset), MT2 (circadian phase-shift)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
