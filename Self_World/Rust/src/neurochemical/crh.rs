//! CRH — corticotropin-releasing hormone; upstream HPA stress drive.
//! Paired with `Self_World/hypothalamus/crh.py`.

pub const INDEX: usize = 14;
pub const NAME: &str = "crh";
pub const BASELINE: f32 = 0.0;
/// Physiological floor for `level`. CRH is pulsatile and the scalar
/// models the stress-drive increment — its documented baseline is
/// literal zero. Between pulses the level genuinely returns to ~zero;
/// a positive floor would fabricate hypothalamic drive.
pub const LEVEL_MIN: f32 = 0.0;
/// Physiological ceiling for `level`. Portal CRH surges several-fold
/// under stress but is among the most tightly regulated signals in
/// the axis (negative feedback via cortisol is fast); sustained
/// maximal drive tops out well below the rail. 0.80 keeps headroom
/// for stress peaks without permitting runaway.
pub const LEVEL_MAX: f32 = 0.80;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.5;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
