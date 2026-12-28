//! Serotonin — mood stability, impulse control, BDNF support.
//! Paired with `Self_World/brainstem/serotonin.py`.

pub const INDEX: usize = 1;
pub const NAME: &str = "serotonin";
pub const BASELINE: f32 = 0.40;
/// Physiological floor for `level`. Raphe firing is near-silent in
/// REM (the model's own network targets ~0.07 there) but never
/// absolute zero — residual 5-HT tone persists, and 5-HT1A autoreceptors
/// need ligand to read. 0.03 sits just under the REM steady state.
pub const LEVEL_MIN: f32 = 0.03;
/// Physiological ceiling for `level`. Tonic 5-HT under SSRI/pro-phylli-
/// lactic regimes rises ~2–3× over baseline; reward/SSRI-saturated
/// signaling is the largest sustained excursion. 0.85 stays sub-rail
/// so the scalar keeps flowing instead of pinning.
pub const LEVEL_MAX: f32 = 0.85;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
/// [5-HT1A (anxiolytic), 5-HT2A (modulatory)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
