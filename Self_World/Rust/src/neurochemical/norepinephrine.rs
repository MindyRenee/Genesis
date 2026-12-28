//! Norepinephrine — arousal, vigilance, orienting response.
//! Paired with `Self_World/brainstem/norepinephrine.py`.

pub const INDEX: usize = 2;
pub const NAME: &str = "norepinephrine";
pub const BASELINE: f32 = 0.30;
/// Physiological floor for `level`. LC firing declines progressively
/// wake→NREM→REM and is near-silent in REM, but residual NE tone
/// persists (alpha-2 autoreceptors still read it). 0.02 sits under
/// the REM trough without permitting literal depletion.
pub const LEVEL_MIN: f32 = 0.02;
/// Physiological ceiling for `level`. Microdialysis shows cortical NE
/// release scales linearly with LC discharge only to ~300–400% of
/// basal and saturates beyond — the transporter/uptake ceiling, not
/// the rail. Stress states top out around the model's 0.60 Stress
/// gate; 0.80 leaves headroom for phasic bursts without pinning.
pub const LEVEL_MAX: f32 = 0.80;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.1;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
