//! Endocannabinoid — retrograde signaling, on-demand dampening.
//! Paired with `Self_World/limbic_system/endocannabinoid.py`.

pub const INDEX: usize = 12;
pub const NAME: &str = "endocannabinoid";
pub const BASELINE: f32 = 0.25;
/// Physiological floor for `level`. Endocannabinoids are synthesized
/// ON DEMAND by postsynaptic depolarization — at rest they are
/// genuinely near-absent (AEA ~1–5 nM, 2-AG ~10–500 nM but phasic).
/// 0.03 admits the quiescent state without literal zero.
pub const LEVEL_MIN: f32 = 0.03;
/// Physiological ceiling for `level`. Exercise and acute stress
/// elevate eCBs acutely as retrograde feedback — a bounded
/// on-demand signal, not a tonic elevation. 0.75 admits the
/// feedback surge while staying sub-rail.
pub const LEVEL_MAX: f32 = 0.75;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.0;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
