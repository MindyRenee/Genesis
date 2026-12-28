//! BDNF — brain-derived neurotrophic factor; plasticity gate.
//! Paired with `Self_World/temporal_lobe/bdnf.py`.

pub const INDEX: usize = 11;
pub const NAME: &str = "bdnf";
pub const BASELINE: f32 = 0.45;
/// Physiological floor for `level`. BDNF is activity-dependent
/// trophic support — chronic stress/cortisol suppresses it and
/// disuse lowers it, but it is never absent (constitutive synthesis
/// persists; it gates plasticity, so zero would mean no learning
/// ever). 0.15 sits under sustained-suppression levels.
pub const LEVEL_MIN: f32 = 0.15;
/// Physiological ceiling for `level`. Exercise and learning raise
/// serum BDNF ~20–50% acutely — a modest fold-change, not a surge.
/// The scalar's 0.45 baseline already sits mid-range; 0.85 admits
/// the enriched state without permitting pharmacological levels.
pub const LEVEL_MAX: f32 = 0.85;
/// TrkB expression and BDNF synthesis adapt slowly.
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.3;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
